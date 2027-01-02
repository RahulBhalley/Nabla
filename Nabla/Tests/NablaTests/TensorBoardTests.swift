import Foundation
import Testing

@testable import Nabla

@Suite struct TensorBoardTests {
  /// The published check value of CRC-32C.
  @Test func checksum() { #expect(crc32c(Data("123456789".utf8)) == 0xE306_9283) }

  private func number(_ data: Data, _ offset: Int, _ bytes: Int) -> UInt64 {
    (0..<bytes).reduce(0) { $0 | UInt64(data[offset + $1]) << (8 * $1) }
  }

  /// Splits a file into records, checking both checksums of each.
  private func records(_ data: Data) -> [Data] {
    func masked(_ part: Data) -> UInt32 {
      let crc = crc32c(part)
      return (crc >> 15 | crc << 17) &+ 0xA282_EAD8
    }
    var (result, at) = ([Data](), 0)
    while at < data.count {
      let length = Int(number(data, at, 8))
      let body = data.subdata(in: at + 12..<at + 12 + length)
      #expect(UInt32(number(data, at + 8, 4)) == masked(data.subdata(in: at..<at + 8)))
      #expect(UInt32(number(data, at + 12 + length, 4)) == masked(body))
      result.append(body)
      at += 16 + length
    }
    return result
  }

  @Test func writesRecords() throws {
    let directory = URL.temporaryDirectory.appending(path: "board-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: directory) }
    let writer = try SummaryWriter(logDirectory: directory)
    try writer.addScalar("loss", 1.5, step: 300)
    try writer.addHistogram("weights", Tensor(shape: [4], values: [0, 1, 2, .nan]), step: 1)
    try writer.addImage("digit", Tensor(shape: [2, 2], values: [0, 0.5, 1, 2]), step: 1)
    let all = records(try Data(contentsOf: writer.file))
    #expect(all.count == 4)
    #expect(all[0].suffix(13) == Data("brain.Event:2".utf8))
    // step 300, then summary { value { tag "loss", simple_value 1.5 } }.
    let scalar: [UInt8] =
      [0x10, 0xAC, 0x02, 0x2A, 13, 0x0A, 11, 0x0A, 4] + Array("loss".utf8)
      + [0x15, 0x00, 0x00, 0xC0, 0x3F]
    #expect(Array(all[1].dropFirst(9)) == scalar)
    #expect(all[3].range(of: Data([0x89, 0x50, 0x4E, 0x47])) != nil)
  }
}

@Suite struct PipelineTests {
  @Test func dropoutMasksMatchAcrossDevices() {
    let make = { Tensor<Float>.dropoutMask([200, 500], rate: 0.25, key: 12345).values }
    let cpu = Compute.$device.withValue(.cpu, operation: make)
    #expect(cpu == Compute.$device.withValue(.gpu, operation: make))
    let dropped = Double(cpu.filter { $0 == 0 }.count) / Double(cpu.count)
    #expect(abs(dropped - 0.25) < 0.01)
    #expect(cpu.allSatisfy { $0 == 0 || abs($0 - 4 / 3) < 1e-6 })
  }
}

@Suite struct SegmentTests {
  @Test func sumsAndMaximaMatchAcrossDevices() {
    var generator = SeededGenerator(seed: 5)
    let values = Tensor<Float>.randomNormal([3000, 3], using: &generator)
    let segments = (0..<3000).map { _ in Int32.random(in: 0..<40, using: &generator) }
    let weights = Tensor<Float>.randomNormal([50, 3], using: &generator)
    func run(_ device: Device) -> [[Float]] {
      Compute.$device.withValue(device) {
        let (sum, back) = valueWithPullback(at: values) { $0.segmentSum(segments, count: 50) }
        return [sum.values, back(weights).values, values.segmentMax(segments, count: 50).values]
      }
    }
    let (cpu, gpu) = (run(.cpu), run(.gpu))
    for (a, b) in zip(cpu, gpu) {
      #expect(a.count == b.count)
      #expect(zip(a, b).allSatisfy { $0 == $1 || abs($0 - $1) < 1e-4 })
    }
    // Segments 40 to 49 are empty.
    #expect(cpu[0].suffix(30).allSatisfy { $0 == 0 })
    #expect(gpu[2].suffix(30).allSatisfy { $0 == -.infinity })
  }
}

@Suite struct PickedTests {
  @Test func matchesAcrossDevicesAndSkipsNegativeLabels() {
    var generator = SeededGenerator(seed: 7)
    let logits = Tensor<Float>.randomNormal([300, 70], using: &generator)
    var labels = (0..<300).map { _ in Int32.random(in: 0..<70, using: &generator) }
    labels[5] = -1
    let weights = Tensor<Float>.randomNormal([300], using: &generator)
    func run(_ device: Device) -> [[Float]] {
      Compute.$device.withValue(device) {
        let (values, back) = valueWithPullback(at: logits) { $0.picked(labels) }
        return [values.values, back(weights).values]
      }
    }
    let (cpu, gpu) = (run(.cpu), run(.gpu))
    #expect(cpu == gpu)
    #expect(cpu[0][5] == 0)
    #expect(cpu[0][0] == logits.values[Int(labels[0])])
    #expect(cpu[1].filter { $0 != 0 }.count == 299)
  }
}

@Suite struct MatrixTileTests {
  // Shapes on both sides of the switch between tile sizes, with edges and batches.
  @Test(arguments: [(1, 64, 9, 64), (1, 65, 17, 71), (3, 96, 40, 100), (2, 63, 8, 200), (5, 7, 31, 13)])
  func productsMatchTheCPU(batches: Int, rows: Int, inner: Int, columns: Int) {
    var generator = SeededGenerator(seed: 11)
    let a = Tensor<Float>.randomNormal([batches, rows, inner], using: &generator)
    let b = Tensor<Float>.randomNormal([batches, inner, columns], using: &generator)
    let cpu = Compute.$device.withValue(.cpu) { matmul(a, b).values }
    let gpu = Compute.$device.withValue(.gpu) { matmul(a, b).values }
    let half = Compute.$device.withValue(.gpu) {
      matmul(a.cast(to: Float16.self), b.cast(to: Float16.self)).cast(to: Float.self).values
    }
    #expect(cpu.count == gpu.count)
    #expect(zip(cpu, gpu).allSatisfy { abs($0 - $1) < 1e-3 })
    #expect(zip(cpu, half).allSatisfy { abs($0 - $1) < 0.1 })
  }
}
