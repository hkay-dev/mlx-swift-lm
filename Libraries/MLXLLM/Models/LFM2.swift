//
//  LFM2.swift
//  mlx-swift-lm
//
//  Created by John Mai on 2025/7/12.
//

// port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/lfm2.py

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LFM2Configuration: Codable, Sendable {
    let modelType: String
    let vocabularySize: Int
    let hiddenSize: Int
    let hiddenLayers: Int
    let attentionHeads: Int
    let kvHeads: Int
    let maxPositionEmbeddings: Int?
    let normEps: Float
    let convBias: Bool
    let convLCache: Int
    private let _blockDim: Int?
    var blockDim: Int { _blockDim ?? hiddenSize }
    private let _blockFFDim: Int?
    var blockFFDim: Int { _blockFFDim ?? hiddenSize }
    let blockMultipleOf: Int
    let blockFFNDimMultiplier: Float
    let blockAutoAdjustFFDim: Bool
    private let _fullAttnIdxs: [Int]?
    private let layerTypes: [String]?
    private let ropeParameters: [String: StringOrNumber]?
    var fullAttnIdxs: [Int] {
        if let fullAttnIdxs = _fullAttnIdxs {
            return fullAttnIdxs
        }

        if let layerTypes {
            return layerTypes.enumerated().compactMap { index, layerType in
                layerType == "full_attention" ? index : nil
            }
        }

        return Array(0 ..< hiddenLayers)
    }
    let ropeTheta: Float
    var headDimensions: Int { hiddenSize / attentionHeads }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case normEps = "norm_eps"
        case convBias = "conv_bias"
        case convLCache = "conv_L_cache"
        case _blockDim = "block_dim"
        case _blockFFDim = "block_ff_dim"
        case blockMultipleOf = "block_multiple_of"
        case blockFFNDimMultiplier = "block_ffn_dim_multiplier"
        case blockAutoAdjustFFDim = "block_auto_adjust_ff_dim"
        case _fullAttnIdxs = "full_attn_idxs"
        case layerTypes = "layer_types"
        case ropeTheta = "rope_theta"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm2"
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 65536
        self.hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        self.hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        self.attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        self.kvHeads = try container.decode(Int.self, forKey: .kvHeads)
        self.maxPositionEmbeddings = try container.decodeIfPresent(
            Int.self, forKey: .maxPositionEmbeddings)
        self.normEps = try container.decode(Float.self, forKey: .normEps)
        self.convBias = try container.decodeIfPresent(Bool.self, forKey: .convBias) ?? false
        self.convLCache = try container.decodeIfPresent(Int.self, forKey: .convLCache) ?? 3
        self._blockDim = try container.decodeIfPresent(Int.self, forKey: ._blockDim)
        self._blockFFDim = try container.decodeIfPresent(Int.self, forKey: ._blockFFDim)
        self.blockMultipleOf =
            try container.decodeIfPresent(Int.self, forKey: .blockMultipleOf) ?? 256
        self.blockFFNDimMultiplier =
            try container.decodeIfPresent(Float.self, forKey: .blockFFNDimMultiplier) ?? 1.0
        self.blockAutoAdjustFFDim =
            try container.decodeIfPresent(Bool.self, forKey: .blockAutoAdjustFFDim) ?? true
        self._fullAttnIdxs = try container.decodeIfPresent([Int].self, forKey: ._fullAttnIdxs)
        self.layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes)
        self.ropeParameters = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)

        let ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1000000.0
        self.ropeTheta = ropeParameters?["rope_theta"]?.asFloat() ?? ropeTheta
    }
}

class LFM2Attention: Module {
    let args: LFM2Configuration
    let scale: Float
    let headDim: Int

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    @ModuleInfo(key: "q_layernorm") var qLayerNorm: RMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: RMSNorm

    let rope: RoPE
    private let fusedQKV = FusedQuantizedLinearProjectionCache()

    public init(_ args: LFM2Configuration) {
        self.args = args

        let dim = args.hiddenSize
        let heads = args.attentionHeads
        let kvHeads = args.kvHeads
        self.headDim = args.headDimensions

        self.scale = pow(Float(headDim), -0.5)

        _qProj.wrappedValue = Linear(dim, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _outProj.wrappedValue = Linear(heads * headDim, dim, bias: false)

        _qLayerNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)
        _kLayerNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.normEps)

        self.rope = RoPE(
            dimensions: headDim,
            traditional: false,
            base: args.ropeTheta
        )
    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (queries, keys, values) = projectPreRope(x)
        let offset = cache?.ropeOffset
        let output = attentionWithCacheUpdate(
            queries: applyRotaryPosition(rope, to: queries, offset: offset),
            keys: applyRotaryPosition(rope, to: keys, offset: offset),
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        return mergeAndProject(output)
    }

    var fusedQKVTraceState: [Module] {
        fusedQKV.fused.map { [$0] } ?? []
    }

    func applyRambleWeightMode() {
        fusedQKV.applyRambleWeightMode()
        let nextOut = transformLinearForRambleWeightMode(outProj)
        if nextOut !== outProj {
            try? update(modules: ModuleChildren(values: ["out_proj": .value(nextOut)]), verify: [])
        }
    }

    @discardableResult
    func prepareFusedQKV() throws -> Bool {
        try fusedQKV.prepare(enabled: true, linears: [qProj, kProj, vProj]) { sourceViews in
            try update(
                modules: ModuleChildren(values: [
                    "q_proj": .value(sourceViews[0]),
                    "k_proj": .value(sourceViews[1]),
                    "v_proj": .value(sourceViews[2]),
                ]), verify: [])
        }
    }

    func projectPreRope(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let (B, L) = (x.dim(0), x.dim(1))
        if let fused = fusedQKV.fused {
            let projected = fused(x)
            let qEnd = args.attentionHeads * headDim
            let kEnd = qEnd + args.kvHeads * headDim
            let queries = qLayerNorm(projected[.ellipsis, ..<qEnd].reshaped(B, L, args.attentionHeads, headDim)).transposed(0, 2, 1, 3)
            let keys = kLayerNorm(projected[.ellipsis, qEnd ..< kEnd].reshaped(B, L, args.kvHeads, headDim)).transposed(0, 2, 1, 3)
            let values = projected[.ellipsis, kEnd...].reshaped(B, L, args.kvHeads, headDim).transposed(0, 2, 1, 3)
            return (queries, keys, values)
        }
        let queries = qLayerNorm(qProj(x).reshaped(B, L, args.attentionHeads, -1)).transposed(0, 2, 1, 3)
        let keys = kLayerNorm(kProj(x).reshaped(B, L, args.kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, L, args.kvHeads, -1).transposed(0, 2, 1, 3)
        return (queries, keys, values)
    }

    func attentionCacheStep(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        cache: KVCache, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let offset = cache.ropeOffset
        return attentionWithCacheUpdate(
            queries: applyRotaryPosition(rope, to: queries, offset: offset),
            keys: applyRotaryPosition(rope, to: keys, offset: offset),
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
    }

    func mergeAndProject(_ attention: MLXArray) -> MLXArray {
        let (B, L) = (attention.dim(0), attention.dim(2))
        return outProj(attention.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

class LFM2ShortConv: Module {
    let args: LFM2Configuration
    let layerIdx: Int
    let lCache: Int
    let bias: Bool

    @ModuleInfo(key: "conv") var conv: Conv1d
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    public init(_ args: LFM2Configuration, layerIdx: Int) {
        self.args = args
        self.layerIdx = layerIdx
        self.lCache = args.convLCache
        self.bias = args.convBias

        _conv.wrappedValue = Conv1d(
            inputChannels: args.hiddenSize,
            outputChannels: args.hiddenSize,
            kernelSize: lCache,
            groups: args.hiddenSize,
            bias: bias
        )

        _inProj.wrappedValue = Linear(args.hiddenSize, 3 * args.hiddenSize, bias: bias)
        _outProj.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: bias)
    }

    public func callAsFunction(_ x: MLXArray, cache: MambaCache?) -> MLXArray {
        let state =
            cache?[0] ?? MLXArray.zeros([x.dim(0), lCache - 1, args.hiddenSize], dtype: x.dtype)
        let (out, newState, history) = forward(x, convState: state)
        if let shortConv = cache as? ShortConvCache {
            shortConv.recordConvStep(state: newState, history: history, width: x.dim(1))
        } else if let cache {
            cache[0] = newState
            cache.advance(x.dim(1))
        }
        return out
    }

    func applyRambleWeightMode() {
        let nextIn = transformLinearForRambleWeightMode(inProj)
        let nextOut = transformLinearForRambleWeightMode(outProj)
        var updates: [String: NestedItem<String, Module>] = [:]
        if nextIn !== inProj { updates["in_proj"] = .value(nextIn) }
        if nextOut !== outProj { updates["out_proj"] = .value(nextOut) }
        if !updates.isEmpty {
            try? update(modules: ModuleChildren(values: updates), verify: [])
        }
    }

    func forward(
        _ x: MLXArray, convState: MLXArray
    ) -> (output: MLXArray, newState: MLXArray, history: MLXArray) {
        let BCx = inProj(x)
        let BCxSplit = BCx.split(parts: 3, axis: -1)
        let B = BCxSplit[0]
        let C = BCxSplit[1]
        let xPart = BCxSplit[2]
        let Bx = concatenated([convState, B * xPart], axis: -2)
        let newState = Bx[0..., (Bx.dim(1) - (lCache - 1))..., 0...]
        let convOut: MLXArray
        if lCache == 3, !bias, conv.weight.ndim == 3, conv.weight.dim(1) == 3, conv.weight.dim(2) == 1 {
            let L = x.dim(1)
            let w = conv.weight.squeezed(axis: -1)
            convOut =
                Bx[0..., 0 ..< L, 0...] * w[0..., 0]
                + Bx[0..., 1 ..< (L + 1), 0...] * w[0..., 1]
                + Bx[0..., 2 ..< (L + 2), 0...] * w[0..., 2]
        } else {
            convOut = conv(Bx)
        }
        let y = C * convOut
        return (outProj(y), newState, Bx)
    }
}

class LFM2MLP: Module, UnaryLayer {
    let hiddenDim: Int
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear
    @ModuleInfo(key: "w3") var w3: Linear
    private let fusedGateUp = FusedQuantizedLinearProjectionCache()

    public init(
        dim: Int,
        ffDim: Int,
        multipleOf: Int,
        autoAdjustFFDim: Bool,
        ffnDimMultiplier: Float?
    ) {
        var adjustedFFDim = ffDim

        if autoAdjustFFDim {
            adjustedFFDim = Int(Float(2 * ffDim) / 3.0)
            if let multiplier = ffnDimMultiplier {
                adjustedFFDim = Int(multiplier * Float(adjustedFFDim))
            }
            adjustedFFDim = multipleOf * ((adjustedFFDim + multipleOf - 1) / multipleOf)
        }
        self.hiddenDim = adjustedFFDim

        _w1.wrappedValue = Linear(dim, adjustedFFDim, bias: false)
        _w2.wrappedValue = Linear(adjustedFFDim, dim, bias: false)
        _w3.wrappedValue = Linear(dim, adjustedFFDim, bias: false)
    }

    var fusedGateUpTraceState: [Module] {
        fusedGateUp.fused.map { [$0] } ?? []
    }

    func applyRambleWeightMode() {
        fusedGateUp.applyRambleWeightMode()
        let nextW2 = transformLinearForRambleWeightMode(w2)
        if nextW2 !== w2 {
            try? update(modules: ModuleChildren(values: ["w2": .value(nextW2)]), verify: [])
        }
    }

    @discardableResult
    func prepareFusedGateUp() throws -> Bool {
        try fusedGateUp.prepare(enabled: true, linears: [w1, w3]) { sourceViews in
            try update(
                modules: ModuleChildren(values: [
                    "w1": .value(sourceViews[0]),
                    "w3": .value(sourceViews[1]),
                ]), verify: [])
        }
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let fused = fusedGateUp.fused {
            let gateUp = fused(x)
            return w2(swiGLU(gateUp[.ellipsis, ..<hiddenDim], gateUp[.ellipsis, hiddenDim...]))
        }
        return w2(swiGLU(w1(x), w3(x)))
    }
}

class LFM2DecoderLayer: Module {
    let isAttentionLayer: Bool

    @ModuleInfo(key: "self_attn") var attention: LFM2Attention?
    @ModuleInfo(key: "conv") var conv: LFM2ShortConv?
    @ModuleInfo(key: "feed_forward") var feedForward: LFM2MLP
    @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm

    public init(_ args: LFM2Configuration, layerIdx: Int) {
        self.isAttentionLayer = args.fullAttnIdxs.contains(layerIdx)

        if isAttentionLayer {
            _attention.wrappedValue = LFM2Attention(args)
        } else {
            _conv.wrappedValue = LFM2ShortConv(args, layerIdx: layerIdx)
        }

        _feedForward.wrappedValue = LFM2MLP(
            dim: args.blockDim,
            ffDim: args.blockFFDim,
            multipleOf: args.blockMultipleOf,
            autoAdjustFFDim: args.blockAutoAdjustFFDim,
            ffnDimMultiplier: args.blockFFNDimMultiplier
        )
        _operatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        _ffnNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
    }

    public func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let r: MLXArray
        if isAttentionLayer {
            r = attention!(operatorNorm(x), mask: mask, cache: cache)
        } else {
            r = conv!(operatorNorm(x), cache: cache as? MambaCache)
        }
        let h = x + r
        let out = h + feedForward(ffnNorm(h))
        return out
    }

    func convLayerBody(x: MLXArray, convState: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let (r, newState, history) = conv!.forward(operatorNorm(x), convState: convState)
        let h = x + r
        return (h + feedForward(ffnNorm(h)), newState, history)
    }

    func attentionPreBody(x: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        attention!.projectPreRope(operatorNorm(x))
    }

    func attentionPostBody(x: MLXArray, attentionOutput: MLXArray) -> MLXArray {
        let r = attention!.mergeAndProject(attentionOutput)
        let h = x + r
        return h + feedForward(ffnNorm(h))
    }

    var fusedProjectionTraceState: [Module] {
        (attention?.fusedQKVTraceState ?? []) + feedForward.fusedGateUpTraceState
    }

    func applyRambleWeightMode() {
        if let attn = attention {
            attn.applyRambleWeightMode()
        }
        if let sc = conv {
            sc.applyRambleWeightMode()
        }
        feedForward.applyRambleWeightMode()
    }
}

public class LFM2ModelInner: Module {
    let args: LFM2Configuration
    let vocabularySize: Int
    let numHiddenLayers: Int

    fileprivate let layers: [LFM2DecoderLayer]

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

    private static let maxCompiledStepWidth = 128
    private let decodeSegments: [CompiledDecodeSegment]
    private let compiledSegments: CompiledDecodeSegmentCache<LFM2ModelInner>

    public init(_ args: LFM2Configuration) {
        self.args = args
        self.vocabularySize = args.vocabularySize
        self.numHiddenLayers = args.hiddenLayers

        precondition(vocabularySize > 0)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: vocabularySize, dimensions: args.hiddenSize)

        let builtLayers = (0 ..< numHiddenLayers).map { i in
            LFM2DecoderLayer(args, layerIdx: i)
        }
        self.layers = builtLayers

        _embeddingNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)

        let segments = CompiledDecodeSegment.schedule(
            linearLayers: builtLayers.map { !$0.isAttentionLayer })
        self.decodeSegments = segments
        self.compiledSegments = CompiledDecodeSegmentCache(
            count: segments.count,
            state: { model, index in
                var modules: [Module] = segments[index].layerIndices.flatMap { i -> [Module] in
                    let layer = model.layers[i]
                    return [layer] + layer.fusedProjectionTraceState
                }
                if index == 0 {
                    modules.append(model.embedTokens)
                }
                if index == segments.count - 1 {
                    modules.append(model.embeddingNorm)
                }
                return modules
            },
            body: { model, index, arguments in
                model.segmentBody(at: index, arguments)
            })
    }

    public func callAsFunction(
        _ inputs: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: [KVCache]? = nil, inputEmbeddings: MLXArray? = nil
    ) -> MLXArray {
        if inputEmbeddings == nil, mask == nil, let caches = cache,
            let step = compiledStep(inputs, caches)
        {
            return step
        }

        var h = inputEmbeddings ?? embedTokens(inputs)

        let mask =
            mask
            ?? {
                let firstAttnIdx = args.fullAttnIdxs.first ?? 0
                let c = cache != nil && firstAttnIdx < cache!.count ? cache![firstAttnIdx] : nil
                return createAttentionMask(h: h, cache: c)
            }()

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }

        return embeddingNorm(h)
    }

    private func segmentBody(at index: Int, _ args: [MLXArray]) -> [MLXArray] {
        let segment = decodeSegments[index]
        var hiddenStates = index == 0 ? embedTokens(args[0]) : args[0]
        let stateOffset = segment.attentionPostLayer == nil ? 1 : 2

        if let post = segment.attentionPostLayer {
            hiddenStates = layers[post].attentionPostBody(
                x: hiddenStates, attentionOutput: args[1])
        }

        var states: [MLXArray] = []
        for (i, layerIndex) in segment.linearLayers.enumerated() {
            let (out, newState, history) = layers[layerIndex].convLayerBody(
                x: hiddenStates, convState: args[stateOffset + i])
            hiddenStates = out
            states.append(newState)
            states.append(history)
        }

        if let pre = segment.attentionPreLayer {
            let (queries, keys, values) = layers[pre].attentionPreBody(x: hiddenStates)
            return [hiddenStates] + states + [queries, keys, values]
        }

        if index == decodeSegments.count - 1 {
            hiddenStates = embeddingNorm(hiddenStates)
        }
        return [hiddenStates] + states
    }

    private func compiledStep(_ inputs: MLXArray, _ cache: [KVCache]) -> MLXArray? {
        guard inputs.ndim == 2, cache.count == layers.count else { return nil }
        let width = inputs.dim(1)
        guard width == 1 || width == 4 || width == 8 || width == 12 || width == 16 || width == 24 || width == 32 || width == 40 || width == 48 || width == 64 || width == 96 || width == 128 else { return nil }

        var convCaches = [MambaCache?](repeating: nil, count: layers.count)
        for (i, layer) in layers.enumerated() {
            if !layer.isAttentionLayer {
                guard let convCache = cache[i] as? MambaCache, convCache[0] != nil else {
                    return nil
                }
                convCaches[i] = convCache
            } else {
                guard usesPlainAttentionCacheRoute(cache[i]) else { return nil }
            }
        }

        let faMask: MLXFast.ScaledDotProductAttentionMaskMode
        if let firstAttnIdx = args.fullAttnIdxs.first, firstAttnIdx < cache.count {
            faMask = createAttentionMask(h: inputs, cache: cache[firstAttnIdx])
        } else {
            faMask = .none
        }

        var carry = inputs
        var pendingAttention: [MLXArray] = []

        for (segmentIndex, segment) in decodeSegments.enumerated() {
            var args: [MLXArray] = [carry] + pendingAttention
            for layerIndex in segment.linearLayers {
                args.append(convCaches[layerIndex]![0]!)
            }

            let outputs = compiledSegments(self, at: segmentIndex, args)

            carry = outputs[0]
            for (i, layerIndex) in segment.linearLayers.enumerated() {
                let convCache = convCaches[layerIndex]!
                let newState = outputs[1 + 2 * i]
                let history = outputs[2 + 2 * i]
                if let shortConv = convCache as? ShortConvCache {
                    shortConv.recordConvStep(state: newState, history: history, width: width)
                } else {
                    convCache[0] = newState
                    convCache.advance(width)
                }
            }

            pendingAttention = []
            if let pre = segment.attentionPreLayer {
                let head = 1 + 2 * segment.linearLayers.count
                let attention = layers[pre].attention!.attentionCacheStep(
                    queries: outputs[head], keys: outputs[head + 1],
                    values: outputs[head + 2], cache: cache[pre], mask: faMask)
                pendingAttention = [attention]
            }
        }

        return carry
    }
}

public class LFM2Model: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    public let model: LFM2ModelInner
    let configuration: LFM2Configuration

    public init(_ args: LFM2Configuration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize

        self.kvHeads = (0 ..< args.hiddenLayers).map { layerIdx in
            args.fullAttnIdxs.contains(layerIdx) ? args.kvHeads : 0
        }

        self.model = LFM2ModelInner(args)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        return model.embedTokens.asLinear(out)
    }

    public func tailLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?,
        from logitsFrom: Int, to logitsTo: Int? = nil, checkpointAfter: Int? = nil
    ) -> LMOutput {
        let out = model(input.tokens, cache: cache)
        let end = logitsTo ?? out.dim(1)
        let tail = (logitsFrom > 0 || end < out.dim(1)) ? out[0..., logitsFrom ..< end, 0...] : out
        return LMOutput(logits: model.embedTokens.asLinear(tail))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitizedWeights: [String: MLXArray] = [:]

        for (name, param) in weights {
            var sanitizedParam = param

            if name.contains("conv.weight") {
                if param.shape[param.shape.count - 1] > param.dim(1) {
                    sanitizedParam = param.transposed(0, 2, 1)
                }
            }

            sanitizedWeights[name] = sanitizedParam
        }

        return sanitizedWeights
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try (0 ..< configuration.hiddenLayers).map { layerIdx in
            if configuration.fullAttnIdxs.contains(layerIdx) {
                try makeAttentionKVCache(parameters: parameters)
            } else {
                ShortConvCache(windowSize: configuration.convLCache - 1)
            }
        }
    }

    public func prepare() throws {
        for layer in model.layers {
            _ = try layer.attention?.prepareFusedQKV()
            _ = try layer.feedForward.prepareFusedGateUp()
            if RambleWeightMode.current != .quant {
                layer.applyRambleWeightMode()
            }
        }
        if RambleWeightMode.current == .fp16 {
            let nextEmb = transformEmbeddingForRambleWeightMode(model.embedTokens)
            if nextEmb !== model.embedTokens {
                try model.update(modules: ModuleChildren(values: ["embed_tokens": .value(nextEmb)]), verify: [])
            }
        }
    }
}

extension LFM2Model: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions

extension LFM2Model {
    public var toolCallFormat: ToolCallFormat? { .lfm2 }
}
