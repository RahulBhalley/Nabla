// swift-tools-version: 6.2
import CompilerPluginSupport
import PackageDescription

let package = Package(
  name: "Nabla",
  platforms: [.macOS(.v14)],
  products: [.library(name: "Nabla", targets: ["Nabla"])],
  dependencies: [
    .package(url: "https://github.com/swiftlang/swift-syntax", exact: "604.0.0")
  ],
  targets: [
    .macro(
      name: "NablaMacros",
      dependencies: [
        .product(name: "SwiftSyntaxMacros", package: "swift-syntax"),
        .product(name: "SwiftCompilerPlugin", package: "swift-syntax"),
      ]),
    .target(
      name: "Nabla", dependencies: ["NablaMacros"],
      // Do not remove without running `scripts/swiftw test -c release`. With the devirtualizer
      // pass on, Swift 6.4.4 miscompiles some gradient rules: wrong gradients (seen in
      // `tripletMarginLoss`) and crashes, with no warning.
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(name: "NablaDemo", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaMNIST", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaBench", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaText", dependencies: ["Nabla"]),
    .executableTarget(name: "nabla-cli", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaCNN", dependencies: ["Nabla"]),
    .target(name: "ExampleSupport", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaTorchMNIST", dependencies: ["Nabla", "ExampleSupport"]),
    .executableTarget(name: "NablaVAE", dependencies: ["Nabla", "ExampleSupport"]),
    .executableTarget(name: "NablaMNISTRNN", dependencies: ["Nabla", "ExampleSupport"]),
    .executableTarget(
      name: "NablaWordLM", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaGCN", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaGAT", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaSuperResolution", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaTranslation", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaRegression", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaReinforce", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaSiamese", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaForwardForward", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaSineWaves", dependencies: ["Nabla", "ExampleSupport"],
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .executableTarget(
      name: "NablaDCGAN", dependencies: ["Nabla", "ExampleSupport"],
      // The compiler bug described above, for this program's own gradient rules.
      swiftSettings: [
        .unsafeFlags(
          ["-Xllvm", "-sil-disable-pass=devirtualizer"], .when(configuration: .release))
      ]),
    .testTarget(name: "NablaTests", dependencies: ["Nabla"]),
  ]
)
