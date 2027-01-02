import Foundation
import Nabla
import Testing

// Runs only with `scripts/safetensors_check.py`, which explains how.

private let folder = ProcessInfo.processInfo.environment["NABLA_SAFETENSORS_INTEROP"]
private let realFile = ProcessInfo.processInfo.environment["NABLA_SAFETENSORS_REAL"]

private struct Expected: Decodable {
  let shape: [Int]
  let values: [String]
}

private struct Summary: Encodable {
  let shape: [Int]
  let sums: [Double]
}

@Suite(.enabled(if: folder != nil)) struct SafeTensorsInteropTests {
  private var directory: URL { URL(fileURLWithPath: folder!) }

  @Test func readsAndRewritesPythonsFile() throws {
    let file = try SafeTensors(contentsOf: directory.appendingPathComponent("python.safetensors"))
    let expected = try JSONDecoder().decode(
      [String: Expected].self,
      from: Data(contentsOf: directory.appendingPathComponent("expected.json")))
    #expect(file.names == expected.keys.sorted())
    for (name, want) in expected {
      let tensor = try #require(file[name])
      let values: [Double]
      switch tensor.dtype {
      case .bool: values = try tensor.booleans().values.map { $0 ? 1 : 0 }
      case .f64: values = try tensor.tensor(of: Double.self).values
      case .f32, .f16, .bf16: values = try tensor.tensor().values.map { Double($0) }
      default: values = try tensor.integers().values.map { Double($0) }
      }
      #expect(tensor.shape == want.shape, "\(name)")
      #expect(values == want.values.map { Double($0)! }, "\(name)")
    }
    try SafeTensors.write(
      file.tensors, to: directory.appendingPathComponent("swift.safetensors"),
      metadata: file.metadata)
  }

  @Test(.enabled(if: realFile != nil)) func summarizesARealFile() throws {
    let file = try SafeTensors(contentsOf: URL(fileURLWithPath: realFile!))
    var found: [String: Summary] = [:]
    for name in file.names {
      let values = try file[name]!.tensor().values
      var (total, magnitude) = (0.0, 0.0)
      for value in values {
        total += Double(value)
        magnitude += Double(value.magnitude)
      }
      found[name] = Summary(shape: file[name]!.shape, sums: [total, magnitude])
    }
    try JSONEncoder().encode(found).write(to: directory.appendingPathComponent("real.json"))
  }
}
