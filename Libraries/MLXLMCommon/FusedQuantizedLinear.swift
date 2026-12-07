// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Default-on rollback switch for the Qwen 3.5/3.6 four-projection GDN fusion.
package let qwen35FourGDNEnabled: Bool = {
    let raw = ProcessInfo.processInfo.environment["MLX_QWEN_FOUR_GDN"]?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
    return raw != "0" && raw != "false" && raw != "off"
}()

/// A fused quantized projection and checkpoint-shaped views into its storage.
///
/// The views let a model keep its public/checkpoint module topology without
/// retaining a second physical copy of the quantized weights.
package struct FusedQuantizedLinearProjection {
    package let fused: QuantizedLinear
    package let sourceViews: [QuantizedLinear]
}

/// A fused projection could not replace its source modules atomically.
///
/// `rollbackError` is non-nil only when restoring the original source modules
/// also failed; callers can then surface both failures while retaining the
/// conservative unfused execution path.
package struct FusedQuantizedLinearPreparationError: Error, CustomStringConvertible {
    package let installationError: any Error
    package let rollbackError: (any Error)?

    package var description: String {
        if let rollbackError {
            return "unable to install fused projection views (\(installationError)); "
                + "restoring the original projections also failed (\(rollbackError))"
        }
        return "unable to install fused projection views (\(installationError)); "
            + "the original projections were restored"
    }
}

/// Lifecycle state for a physical projection derived from several registered
/// quantized linears.
///
/// The cache is intentionally not synchronized. Its only mutating operations
/// run during model loading or an explicit model update, both of which require
/// exclusive access. Inference only reads ``fused`` after the model has been
/// published, avoiding a lock in the token-generation hot path.
package final class FusedQuantizedLinearProjectionCache {
    private enum State {
        case unprepared
        case preparing
        case ready
        case ineligible
    }

    private var state = State.unprepared
    package private(set) var fused: Linear?

    package init() {}

    package var isPrepared: Bool {
        state == .ready && fused != nil
    }

    /// Drop derived state after any source-module or source-parameter update.
    /// Invalidations caused by installing the cache's own storage-sharing views
    /// are ignored; the preparation transaction publishes `fused` only after
    /// every view has been installed successfully.
    package func invalidate() {
        guard state != .preparing else { return }
        fused = nil
        state = .unprepared
    }

    /// Build and publish the fused projection once for the current source
    /// topology. A failed or ineligible attempt is terminal until a subsequent
    /// source update calls ``invalidate()``.
    @discardableResult
    package func prepare(
        enabled: Bool,
        linears: [Linear],
        installSourceModules: ([Linear]) throws -> Void
    ) throws -> Bool {
        guard enabled else { return false }

        switch state {
        case .ready:
            return fused != nil
        case .preparing, .ineligible:
            return false
        case .unprepared:
            break
        }

        state = .preparing
        guard let projection = fuseQuantizedLinearProjections(linears),
            projection.sourceViews.count == linears.count
        else {
            state = .ineligible
            return false
        }

        do {
            try installSourceModules(projection.sourceViews)
        } catch let installationError {
            let rollbackError: (any Error)?
            do {
                try installSourceModules(linears)
                rollbackError = nil
            } catch let error {
                rollbackError = error
            }
            fused = nil
            state = .ineligible
            throw FusedQuantizedLinearPreparationError(
                installationError: installationError,
                rollbackError: rollbackError)
        }

        fused = projection.fused
        state = .ready
        return true
    }
}

/// Coalesce compatible quantized linears along their output dimension.
///
/// This is intentionally stricter than merely casting to `QuantizedLinear`:
/// custom subclasses may add behavior, adapters, or state that cannot be
/// represented by one stock quantized matmul. Incompatible inputs return
/// `nil` and callers keep their original projections.
package func fuseQuantizedLinearProjections(
    _ linears: [Linear]
) -> FusedQuantizedLinearProjection? {
    guard linears.count > 1 else { return nil }

    let projections = linears.compactMap { $0 as? QuantizedLinear }
    guard projections.count == linears.count,
        zip(linears, projections).allSatisfy({ linear, projection in
            ObjectIdentifier(type(of: linear)) == ObjectIdentifier(QuantizedLinear.self)
                && linear === projection
        }),
        let first = projections.first,
        first.bias == nil,
        first.globalScale == nil,
        first.weight.ndim == 2,
        first.weight.dim(0) == first.shape.0,
        first.scales.ndim == 2,
        first.scales.dim(0) == first.shape.0,
        first.biases == nil || first.biases?.shape == first.scales.shape
    else {
        return nil
    }

    let hasQuantizationBiases = first.biases != nil
    guard
        projections.allSatisfy({ projection in
            projection.bias == nil
                && projection.globalScale == nil
                && projection.bits == first.bits
                && projection.groupSize == first.groupSize
                && projection.mode == first.mode
                && projection.shape.1 == first.shape.1
                && projection.weight.ndim == 2
                && projection.weight.dim(0) == projection.shape.0
                && projection.weight.dim(1) == first.weight.dim(1)
                && projection.weight.dtype == first.weight.dtype
                && projection.scales.ndim == 2
                && projection.scales.dim(0) == projection.shape.0
                && projection.scales.dim(1) == first.scales.dim(1)
                && projection.scales.dtype == first.scales.dtype
                && (projection.biases != nil) == hasQuantizationBiases
                && (projection.biases == nil || projection.biases?.shape == projection.scales.shape)
                && projection.biases?.dtype == first.biases?.dtype
        })
    else {
        return nil
    }

    let fusedWeight = concatenated(projections.map(\.weight), axis: 0)
    let fusedScales = concatenated(projections.map(\.scales), axis: 0)
    let fusedBiases =
        hasQuantizationBiases
        ? concatenated(projections.compactMap(\.biases), axis: 0)
        : nil

    // Realize the concatenations once. The fused projection and the named
    // source views below then share this materialized backing storage.
    eval(fusedWeight, fusedScales)
    if let fusedBiases {
        eval(fusedBiases)
    }

    let fused = QuantizedLinear(
        weight: fusedWeight,
        bias: nil,
        scales: fusedScales,
        biases: fusedBiases,
        groupSize: first.groupSize,
        bits: first.bits,
        mode: first.mode)
    fused.freeze()

    var start = 0
    let sourceViews = projections.map { projection in
        let end = start + projection.shape.0
        defer { start = end }

        let rows = start ..< end
        let view = QuantizedLinear(
            weight: fusedWeight[rows],
            bias: nil,
            scales: fusedScales[rows],
            biases: fusedBiases.map { $0[rows] },
            groupSize: first.groupSize,
            bits: first.bits,
            mode: first.mode)
        view.freeze()
        return view
    }

    return FusedQuantizedLinearProjection(fused: fused, sourceViews: sourceViews)
}


/// Optional in-memory weight format transform for high-RAM Apple Silicon Macs (M5 Max 128 GB),
/// controlled by `MLX_RAMBLE_WEIGHT_MODE`:
/// - `fp16`: lossless dequantize QuantizedLinear/QuantizedEmbedding into native float16/bfloat16 Linear/Embedding
/// - `repack`: lossless 3-bit -> 4-bit and 6-bit -> 8-bit bit-exact repacking (same scales & biases)
package enum RambleWeightMode: String {
    case quant
    case repack
    case fp16

    package static var current: RambleWeightMode {
        let raw = ProcessInfo.processInfo.environment["MLX_RAMBLE_WEIGHT_MODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "quant"
        return RambleWeightMode(rawValue: raw) ?? .quant
    }
}

/// Losslessly widens affine quantized uint32 packed weights from 3-bit -> 4-bit or 6-bit -> 8-bit,
/// keeping identical scales and biases (100% bit-exact dequantized values, power-of-2 uint4 loads).
private func losslessWidenAffineWeight(_ w: MLXArray, fromBits: Int, toBits: Int) -> MLXArray {
    // Unpack exact integer codes [0 ..< (1 << fromBits)] by dequantizing with scale=1, bias=0,
    // then quantizing back with scale=1, bias=0 into toBits!
    // Wait: simpler & exact via bit shifts in uint32 on GPU:
    let rows = w.dim(0)
    let words = w.dim(1)
    let cols = words * 32 / fromBits
    let mask = UInt32((1 << fromBits) - 1)
    if fromBits == 3 && toBits == 4 {
        // 3 words = 32 x 3-bit values -> 4 words = 32 x 4-bit values
        let g = w.reshaped(rows, words / 3, 3)
        let w0 = g[0..., 0..., 0]
        let w1 = g[0..., 0..., 1]
        let w2 = g[0..., 0..., 2]
        // Extract 32 3-bit codes per group of 3 words
        func code(_ idx: Int) -> MLXArray {
            let bit = idx * 3
            let wi = bit / 32
            let sh = UInt32(bit % 32)
            let src = wi == 0 ? w0 : (wi == 1 ? w1 : w2)
            var v = rightShift(src, MLXArray(sh))
            if sh + 3 > 32 {
                let nxt = wi == 0 ? w1 : w2
                v = bitwiseOr(v, leftShift(nxt, MLXArray(UInt32(32 - sh))))
            }
            return bitwiseAnd(v, MLXArray(mask))
        }
        var outWords: [MLXArray] = []
        for ow in 0 ..< 4 {
            var acc = code(ow * 8)
            for j in 1 ..< 8 {
                acc = bitwiseOr(acc, leftShift(code(ow * 8 + j), MLXArray(UInt32(j * 4))))
            }
            outWords.append(acc)
        }
        return stacked(outWords, axis: -1).reshaped(rows, cols * toBits / 32)
    } else if fromBits == 6 && toBits == 8 {
        // 3 words = 16 x 6-bit values -> 4 words = 16 x 8-bit values
        let g = w.reshaped(rows, words / 3, 3)
        let w0 = g[0..., 0..., 0]
        let w1 = g[0..., 0..., 1]
        let w2 = g[0..., 0..., 2]
        func code(_ idx: Int) -> MLXArray {
            let bit = idx * 6
            let wi = bit / 32
            let sh = UInt32(bit % 32)
            let src = wi == 0 ? w0 : (wi == 1 ? w1 : w2)
            var v = rightShift(src, MLXArray(sh))
            if sh + 6 > 32 {
                let nxt = wi == 0 ? w1 : w2
                v = bitwiseOr(v, leftShift(nxt, MLXArray(UInt32(32 - sh))))
            }
            return bitwiseAnd(v, MLXArray(mask))
        }
        var outWords: [MLXArray] = []
        for ow in 0 ..< 4 {
            var acc = code(ow * 4)
            for j in 1 ..< 4 {
                acc = bitwiseOr(acc, leftShift(code(ow * 4 + j), MLXArray(UInt32(j * 8))))
            }
            outWords.append(acc)
        }
        return stacked(outWords, axis: -1).reshaped(rows, cols * toBits / 32)
    }
    return w
}

package func transformLinearForRambleWeightMode(_ linear: Linear) -> Linear {
    let mode = RambleWeightMode.current
    guard mode != .quant,
        let q = linear as? QuantizedLinear,
        ObjectIdentifier(type(of: linear)) == ObjectIdentifier(QuantizedLinear.self),
        q.mode == .affine, q.globalScale == nil
    else { return linear }

    switch mode {
    case .quant:
        return linear
    case .fp16:
        let w = MLX.dequantized(
            q.weight, scales: q.scales, biases: q.biases,
            groupSize: q.groupSize, bits: q.bits, mode: q.mode)
        eval(w)
        let dense = Linear(weight: w, bias: q.bias)
        dense.freeze()
        return dense
    case .repack:
        let targetBits: Int? = (q.bits == 3) ? 4 : (q.bits == 6 ? 8 : nil)
        guard let toBits = targetBits else { return linear }
        let widened = losslessWidenAffineWeight(q.weight, fromBits: q.bits, toBits: toBits)
        eval(widened)
        let repacked = QuantizedLinear(
            weight: widened, bias: q.bias,
            scales: q.scales, biases: q.biases,
            groupSize: q.groupSize, bits: toBits, mode: q.mode)
        repacked.freeze()
        return repacked
    }
}

package func transformEmbeddingForRambleWeightMode(_ embedding: Embedding) -> Embedding {
    let mode = RambleWeightMode.current
    guard mode == .fp16,
        let q = embedding as? QuantizedEmbedding,
        ObjectIdentifier(type(of: embedding)) == ObjectIdentifier(QuantizedEmbedding.self),
        q.mode == .affine
    else { return embedding }
    let w = MLX.dequantized(
        q.weight, scales: q.scales, biases: q.biases,
        groupSize: q.groupSize, bits: q.bits, mode: q.mode)
    eval(w)
    let dense = Embedding(weight: w)
    dense.freeze()
    return dense
}

extension FusedQuantizedLinearProjectionCache {
    package func applyRambleWeightMode() {
        guard let current = fused else { return }
        let next = transformLinearForRambleWeightMode(current)
        if next !== current {
            fused = next
        }
    }
}
