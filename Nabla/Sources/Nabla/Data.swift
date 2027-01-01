/// A collection of examples that can be fetched a batch at a time.
public protocol Dataset {
  associatedtype Batch
  var count: Int { get }
  func batch(_ indices: [Int]) -> Batch
}

/// Inputs and integer labels, one example per row.
public struct LabeledDataset: Dataset {
  public let inputs: Tensor<Float>
  public let labels: Tensor<Int32>

  public init(inputs: Tensor<Float>, labels: Tensor<Int32>) {
    precondition(
      inputs.rank > 0 && labels.rank == 1 && inputs.shape[0] == labels.count,
      "need one label per input, got \(inputs.shape) and \(labels.shape)")
    self.inputs = inputs
    self.labels = labels
  }

  public var count: Int { labels.count }

  public func batch(_ indices: [Int]) -> (inputs: Tensor<Float>, labels: Tensor<Int32>) {
    let all = labels.values
    return (
      inputs.rows(indices.map { Int32($0) }),
      Tensor<Int32>(shape: [indices.count], values: indices.map { all[$0] }))
  }
}

/// Splits a dataset into batches, reshuffling each epoch from a seed.
public struct DataLoader<Source: Dataset> {
  public let dataset: Source
  public let batchSize: Int
  public let shuffle: Bool
  public let dropLast: Bool
  private var generator: SeededGenerator

  public init(
    _ dataset: Source, batchSize: Int, shuffle: Bool = true, dropLast: Bool = false,
    seed: UInt64 = 0
  ) {
    precondition(batchSize > 0, "batch size must be positive")
    self.dataset = dataset
    self.batchSize = batchSize
    self.shuffle = shuffle
    self.dropLast = dropLast
    generator = SeededGenerator(seed: seed)
  }

  /// The batches of the next pass over the data, built as they are asked for.
  public mutating func epoch() -> LazyMapSequence<[[Int]], Source.Batch> {
    var order = Array(0..<dataset.count)
    if shuffle { order.shuffle(using: &generator) }
    var batches: [[Int]] = []
    for start in stride(from: 0, to: order.count, by: batchSize) {
      let end = min(start + batchSize, order.count)
      if dropLast && end - start < batchSize { break }
      batches.append(Array(order[start..<end]))
    }
    let dataset = self.dataset
    return batches.lazy.map { dataset.batch($0) }
  }
}
