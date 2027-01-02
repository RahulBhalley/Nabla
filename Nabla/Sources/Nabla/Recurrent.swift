// torch.nn's recurrent cells and layers.

/// One time step. The state of each example is one row of `stateSize` numbers whose first
/// `hiddenSize` are the output.
public protocol RecurrentCell: ParameterContainer {
  var hiddenSize: Int { get }
  var stateSize: Int { get }

  @differentiable(reverse)
  func callAsFunction(_ input: Tensor<Float>, _ state: Tensor<Float>) -> Tensor<Float>
}

extension RecurrentCell {
  /// `[batch, stateSize]` of zeros.
  public func zeroState(batch: Int) -> Tensor<Float> { .zeros([batch, stateSize]) }
}

private func recurrentWeight(
  _ shape: [Int], hidden: Int, using generator: inout SeededGenerator
) -> Tensor<Float> {
  let limit = 1 / Double(hidden).squareRoot()
  return .randomUniform(shape, low: -limit, high: limit, using: &generator)
}

/// `h' = f(x W + h U + bias + hiddenBias)` with `f` tanh or ReLU. The two biases are
/// PyTorch's `bias_ih` and `bias_hh`.
@Model
public struct RNNCell: RecurrentCell {
  public var inputWeight: Tensor<Float>
  public var hiddenWeight: Tensor<Float>
  public var bias: Tensor<Float>
  public var hiddenBias: Tensor<Float>
  @noDerivative public let hiddenSize: Int
  @noDerivative public let relu: Bool
  public var stateSize: Int { hiddenSize }

  public init(inputs: Int, hidden: Int, relu: Bool = false, using generator: inout SeededGenerator) {
    inputWeight = recurrentWeight([inputs, hidden], hidden: hidden, using: &generator)
    hiddenWeight = recurrentWeight([hidden, hidden], hidden: hidden, using: &generator)
    bias = recurrentWeight([hidden], hidden: hidden, using: &generator)
    hiddenBias = recurrentWeight([hidden], hidden: hidden, using: &generator)
    hiddenSize = hidden
    self.relu = relu
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, _ state: Tensor<Float>) -> Tensor<Float> {
    let sum = matmul(input, inputWeight) + matmul(state, hiddenWeight) + (bias + hiddenBias)
    return relu ? sum.relu() : sum.tanh()
  }
}

/// A long short-term memory cell. The state is `[batch, 2 * hidden]`: the hidden values,
/// then the memory cell.
@Model
public struct LSTMCell: RecurrentCell {
  /// `[inputs, 4 * hidden]`, for the input, forget, new value and output parts in that order.
  public var inputWeight: Tensor<Float>
  public var hiddenWeight: Tensor<Float>
  public var bias: Tensor<Float>
  /// PyTorch's `bias_hh`; `bias` is its `bias_ih`.
  public var hiddenBias: Tensor<Float>
  @noDerivative public let hiddenSize: Int
  public var stateSize: Int { 2 * hiddenSize }

  public init(inputs: Int, hidden: Int, using generator: inout SeededGenerator) {
    inputWeight = recurrentWeight([inputs, 4 * hidden], hidden: hidden, using: &generator)
    hiddenWeight = recurrentWeight([hidden, 4 * hidden], hidden: hidden, using: &generator)
    bias = recurrentWeight([4 * hidden], hidden: hidden, using: &generator)
    hiddenBias = recurrentWeight([4 * hidden], hidden: hidden, using: &generator)
    hiddenSize = hidden
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, _ state: Tensor<Float>) -> Tensor<Float> {
    let h = withoutDerivative(at: hiddenSize)
    let previous = state.slice(0..<h, axis: 1)
    let memory = state.slice(h..<2 * h, axis: 1)
    let all = matmul(input, inputWeight) + matmul(previous, hiddenWeight)
      + (bias + hiddenBias)
    let keep = all.slice(h..<2 * h, axis: 1).sigmoid()
    let take = all.slice(0..<h, axis: 1).sigmoid()
    let new = all.slice(2 * h..<3 * h, axis: 1).tanh()
    let show = all.slice(3 * h..<4 * h, axis: 1).sigmoid()
    let next = keep * memory + take * new
    return (show * next.tanh()).concatenated(with: next, axis: 1)
  }
}

/// A gated recurrent unit, as PyTorch defines it.
@Model
public struct GRUCell: RecurrentCell {
  /// `[inputs, 3 * hidden]`, for the reset gate, update gate and new value in that order.
  public var inputWeight: Tensor<Float>
  public var hiddenWeight: Tensor<Float>
  public var bias: Tensor<Float>
  /// PyTorch's `bias_hh`. The reset gate scales its part for the new value.
  public var hiddenBias: Tensor<Float>
  @noDerivative public let hiddenSize: Int
  public var stateSize: Int { hiddenSize }

  public init(inputs: Int, hidden: Int, using generator: inout SeededGenerator) {
    inputWeight = recurrentWeight([inputs, 3 * hidden], hidden: hidden, using: &generator)
    hiddenWeight = recurrentWeight([hidden, 3 * hidden], hidden: hidden, using: &generator)
    bias = recurrentWeight([3 * hidden], hidden: hidden, using: &generator)
    hiddenBias = recurrentWeight([3 * hidden], hidden: hidden, using: &generator)
    hiddenSize = hidden
  }

  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, _ state: Tensor<Float>) -> Tensor<Float> {
    let h = withoutDerivative(at: hiddenSize)
    let fromInput = matmul(input, inputWeight) + bias
    let fromState = matmul(state, hiddenWeight) + hiddenBias
    let gates = (fromInput.slice(0..<2 * h, axis: 1) + fromState.slice(0..<2 * h, axis: 1))
      .sigmoid()
    let reset = gates.slice(0..<h, axis: 1)
    let update = gates.slice(h..<2 * h, axis: 1)
    let new =
      (fromInput.slice(2 * h..<3 * h, axis: 1)
      + reset * fromState.slice(2 * h..<3 * h, axis: 1)).tanh()
    return new + update * (state - new)
  }
}

/// The output `[batch, time, directions * hidden]` of the last layer, and the final state
/// `[layers * directions, batch, stateSize]`.
public struct RecurrentResult: Differentiable {
  public var output: Tensor<Float>
  public var state: Tensor<Float>

  @differentiable(reverse)
  public init(output: Tensor<Float>, state: Tensor<Float>) {
    self.output = output
    self.state = state
  }
}

/// A cell run over `[batch, time, inputs]`, in one or more stacked layers, optionally also
/// from last to first. Use it as `RNN`, `LSTM` or `GRU`.
@Model
public struct Recurrent<Cell: RecurrentCell>: Layer {
  /// Layer by layer; a bidirectional layer has its forward cell then its backward one.
  public var cells: [Cell]
  @noDerivative public let directions: Int
  /// Applied to the output of every layer but the last while training.
  @noDerivative public let dropout: Dropout

  public init(cells: [Cell], bidirectional: Bool, dropout: Float, seed: UInt64) {
    directions = bidirectional ? 2 : 1
    precondition(
      !cells.isEmpty && cells.count % (bidirectional ? 2 : 1) == 0, "wrong number of cells")
    self.cells = cells
    self.dropout = Dropout(rate: dropout, seed: seed)
  }

  /// Starts from zeros and returns the output only.
  @differentiable(reverse)
  public func callAsFunction(_ input: Tensor<Float>, mode: Mode = .inference) -> Tensor<Float> {
    let zero = withoutDerivative(at: zeroState(batch: input.shape[0]))
    return run(input, from: zero, mode: mode).output
  }

  /// `[layers * directions, batch, stateSize]` of zeros.
  public func zeroState(batch: Int) -> Tensor<Float> {
    withoutDerivative(at: .zeros([cells.count, batch, cells[0].stateSize]))
  }

  @differentiable(reverse)
  public func run(
    _ input: Tensor<Float>, from state: Tensor<Float>, mode: Mode = .inference
  ) -> RecurrentResult {
    let shape = withoutDerivative(at: input.shape)
    precondition(shape.count == 3 && shape[1] > 0, "need [batch, time, inputs], got \(shape)")
    precondition(
      state.shape == [cells.count, shape[0], cells[0].stateSize], "bad state \(state.shape)")
    var value = input
    var states = runLayer(0, value, state)
    value = states.output
    var final = states.state
    for layer in 1..<withoutDerivative(at: cells.count / directions) {
      states = runLayer(layer, dropout(value, mode: mode), state)
      value = states.output
      final = final.concatenated(with: states.state, axis: 0)
    }
    return RecurrentResult(output: value, state: final)
  }

  @differentiable(reverse, wrt: (self, input, state))
  private func runLayer(_ layer: Int, _ input: Tensor<Float>, _ state: Tensor<Float>)
    -> RecurrentResult
  {
    let first = withoutDerivative(at: layer * directions)
    let forward = runCell(first, input, state, reversed: false)
    if withoutDerivative(at: directions) == 1 { return forward }
    let backward = runCell(first + 1, input, state, reversed: true)
    return RecurrentResult(
      output: forward.output.concatenated(with: backward.output, axis: 2),
      state: forward.state.concatenated(with: backward.state, axis: 0))
  }

  @differentiable(reverse, wrt: (self, input, state))
  private func runCell(
    _ index: Int, _ input: Tensor<Float>, _ state: Tensor<Float>, reversed: Bool
  ) -> RecurrentResult {
    let shape = withoutDerivative(at: input.shape)
    let (batch, time, inputs) = (shape[0], shape[1], shape[2])
    let size = withoutDerivative(at: cells[index].stateSize)
    let hidden = withoutDerivative(at: cells[index].hiddenSize)
    var current = state.slice(index..<index + 1, axis: 0).reshaped(to: [batch, size])
    var outputs: [Tensor<Float>] = []
    for step in 0..<withoutDerivative(at: time) {
      let t = withoutDerivative(at: reversed ? time - 1 - step : step)
      let x = input.slice(t..<t + 1, axis: 1).reshaped(to: [batch, inputs])
      current = cells[index](x, current)
      let out = current.slice(0..<hidden, axis: 1).reshaped(to: [batch, 1, hidden])
      outputs += [out]
    }
    // A backward pass produces the last time first.
    let joined = Tensor<Float>.concatenated(outputs, axis: 1, backwards: reversed)
    return RecurrentResult(output: joined, state: current.reshaped(to: [1, batch, size]))
  }
}

public typealias RNN = Recurrent<RNNCell>
public typealias LSTM = Recurrent<LSTMCell>
public typealias GRU = Recurrent<GRUCell>

private func stacked<Cell>(
  inputs: Int, hidden: Int, layers: Int, bidirectional: Bool, make: (Int) -> Cell
) -> [Cell] {
  precondition(layers > 0 && hidden > 0, "need at least one layer and one hidden value")
  let directions = bidirectional ? 2 : 1
  return (0..<layers * directions).map { make($0 < directions ? inputs : directions * hidden) }
}

extension Recurrent where Cell == RNNCell {
  public init(
    inputs: Int, hidden: Int, layers: Int = 1, relu: Bool = false, bidirectional: Bool = false,
    dropout: Float = 0, using generator: inout SeededGenerator
  ) {
    let cells = stacked(inputs: inputs, hidden: hidden, layers: layers, bidirectional: bidirectional) {
      RNNCell(inputs: $0, hidden: hidden, relu: relu, using: &generator)
    }
    self.init(
      cells: cells, bidirectional: bidirectional, dropout: dropout,
      seed: dropout > 0 ? generator.next() : 0)
  }
}

extension Recurrent where Cell == LSTMCell {
  public init(
    inputs: Int, hidden: Int, layers: Int = 1, bidirectional: Bool = false, dropout: Float = 0,
    using generator: inout SeededGenerator
  ) {
    let cells = stacked(inputs: inputs, hidden: hidden, layers: layers, bidirectional: bidirectional) {
      LSTMCell(inputs: $0, hidden: hidden, using: &generator)
    }
    self.init(
      cells: cells, bidirectional: bidirectional, dropout: dropout,
      seed: dropout > 0 ? generator.next() : 0)
  }
}

extension Recurrent where Cell == GRUCell {
  public init(
    inputs: Int, hidden: Int, layers: Int = 1, bidirectional: Bool = false, dropout: Float = 0,
    using generator: inout SeededGenerator
  ) {
    let cells = stacked(inputs: inputs, hidden: hidden, layers: layers, bidirectional: bidirectional) {
      GRUCell(inputs: $0, hidden: hidden, using: &generator)
    }
    self.init(
      cells: cells, bidirectional: bidirectional, dropout: dropout,
      seed: dropout > 0 ? generator.next() : 0)
  }
}
