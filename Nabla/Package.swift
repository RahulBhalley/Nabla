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
    .target(name: "Nabla", dependencies: ["NablaMacros"]),
    .executableTarget(name: "NablaDemo", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaMNIST", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaBench", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaText", dependencies: ["Nabla"]),
    .executableTarget(name: "NablaCNN", dependencies: ["Nabla"]),
    .testTarget(name: "NablaTests", dependencies: ["Nabla"]),
  ]
)
