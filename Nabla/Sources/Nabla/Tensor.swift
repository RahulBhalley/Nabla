/// A multidimensional array with value semantics, stored contiguously in row-major order.
public struct Tensor<Element: TensorElement>: Sendable, Equatable {
  public private(set) var shape: [Int]
  /// Immutable, so copies of a tensor share it.
  let storage: Storage<Element>

  /// Elements in row-major order. Reading them waits for any GPU work that produces them.
  public var values: [Element] { storage.array }

  init(shape: [Int], storage: Storage<Element>) {
    precondition(elementCount(shape) == storage.count, "shape \(shape) does not fit storage")
    self.shape = shape
    self.storage = storage
  }

  public init(shape: [Int], values: [Element]) {
    precondition(shape.allSatisfy { $0 >= 0 }, "shape \(shape) has a negative size")
    precondition(
      elementCount(shape) == values.count,
      "shape \(shape) needs \(elementCount(shape)) values, got \(values.count)")
    self.shape = shape
    self.storage = Storage(values)
  }

  public static func == (lhs: Tensor, rhs: Tensor) -> Bool {
    lhs.shape == rhs.shape && (lhs.storage === rhs.storage || lhs.values == rhs.values)
  }

  /// A rank 0 tensor.
  public init(_ scalar: Element) { self.init(shape: [], values: [scalar]) }

  public init(shape: [Int], repeating value: Element) {
    self.init(shape: shape, values: Array(repeating: value, count: elementCount(shape)))
  }

  public var rank: Int { shape.count }
  public var count: Int { storage.count }

  public static func zeros(_ shape: [Int]) -> Tensor {
    Tensor(shape: shape, repeating: .zeroValue)
  }

  public subscript(_ indices: Int...) -> Element {
    precondition(indices.count == rank, "\(indices.count) indices for a rank \(rank) tensor")
    var offset = 0
    for (index, size) in zip(indices, shape) {
      precondition(index >= 0 && index < size, "index \(indices) is outside shape \(shape)")
      offset = offset * size + index
    }
    return values[offset]
  }

  /// Turns a negative axis, counted from the end, into a positive one.
  func normalized(axis: Int) -> Int {
    precondition(axis >= -rank && axis < rank, "axis \(axis) is outside rank \(rank)")
    return axis < 0 ? axis + rank : axis
  }
}

extension Tensor where Element: FloatingElement {
  public static func ones(_ shape: [Int]) -> Tensor { Tensor(shape: shape, repeating: 1) }

  public static func full(_ shape: [Int], _ value: Element) -> Tensor {
    Tensor(shape: shape, repeating: value)
  }

  /// 0, 1, ... count - 1.
  public static func arange(_ count: Int) -> Tensor {
    Tensor(shape: [count], values: (0..<count).map { Element($0) })
  }
}
