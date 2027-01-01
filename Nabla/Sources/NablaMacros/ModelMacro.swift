import SwiftCompilerPlugin
import SwiftSyntax
import SwiftSyntaxMacros

struct Property {
  let name: String
  let type: String
}

/// Stored `var` properties that take part in differentiation.
func differentiableProperties(
  of declaration: some DeclGroupSyntax
) throws -> [Property] {
  var result: [Property] = []
  for member in declaration.memberBlock.members {
    guard let variable = member.decl.as(VariableDeclSyntax.self),
      variable.bindingSpecifier.tokenKind == .keyword(.var),
      !variable.modifiers.contains(where: { $0.name.text == "static" }),
      !variable.attributes.contains(where: {
        $0.as(AttributeSyntax.self)?.attributeName.trimmedDescription == "noDerivative"
      })
    else { continue }
    for binding in variable.bindings {
      // Computed properties have an accessor block and are skipped.
      if binding.accessorBlock != nil { continue }
      guard let name = binding.pattern.as(IdentifierPatternSyntax.self)?.identifier.text,
        let type = binding.typeAnnotation?.type.trimmedDescription
      else {
        throw ModelError.missingType(binding.pattern.trimmedDescription)
      }
      result.append(Property(name: name, type: type))
    }
  }
  return result
}

enum ModelError: Error, CustomStringConvertible {
  case notAStruct
  case missingType(String)

  var description: String {
    switch self {
    case .notAStruct: return "@Model can only be applied to a struct"
    case .missingType(let name): return "@Model needs an explicit type for '\(name)'"
    }
  }
}

public struct ModelMacro: MemberMacro, ExtensionMacro {
  public static func expansion(
    of node: AttributeSyntax,
    providingMembersOf declaration: some DeclGroupSyntax,
    conformingTo protocols: [TypeSyntax],
    in context: some MacroExpansionContext
  ) throws -> [DeclSyntax] {
    guard declaration.is(StructDeclSyntax.self) else { throw ModelError.notAStruct }
    let properties = try differentiableProperties(of: declaration)
    let access = declaration.modifiers.contains { $0.name.text == "public" } ? "public " : ""

    let fields = properties
      .map { "\(access)var \($0.name): \($0.type).TangentVector" }
      .joined(separator: "\n")
    let parameters = properties
      .map { "\($0.name): \($0.type).TangentVector" }
      .joined(separator: ", ")
    let assignments = properties
      .map { "self.\($0.name) = \($0.name)" }
      .joined(separator: "\n")
    func each(_ line: (String) -> String) -> String {
      properties.map { line($0.name) }.joined(separator: "\n")
    }
    let zeros = properties.map { "\($0.name): .zero" }.joined(separator: ", ")
    func memberwise(_ symbol: String) -> String {
      properties.map { "\($0.name): lhs.\($0.name) \(symbol) rhs.\($0.name)" }
        .joined(separator: ", ")
    }

    let tangent: DeclSyntax = """
      \(raw: access)struct TangentVector: Differentiable, AdditiveArithmetic, ParameterVector {
        \(raw: access)typealias TangentVector = Self
        \(raw: fields)
        \(raw: access)init(\(raw: parameters)) {
          \(raw: assignments)
        }
        \(raw: access)static var zero: Self { Self(\(raw: zeros)) }
        \(raw: access)static func + (lhs: Self, rhs: Self) -> Self { Self(\(raw: memberwise("+"))) }
        \(raw: access)static func - (lhs: Self, rhs: Self) -> Self { Self(\(raw: memberwise("-"))) }
        \(raw: access)mutating func combine(_ other: Self, _ body: (inout Tensor<Float>, Tensor<Float>) -> Void) {
          \(raw: each { "self.\($0).combine(other.\($0), body)" })
        }
      }
      """
    let move: DeclSyntax = """
      \(raw: access)mutating func move(by offset: TangentVector) {
        \(raw: each { "self.\($0).move(by: offset.\($0))" })
      }
      """
    let values = properties.map { "\($0.name): \($0.name).parameterValues" }.joined(separator: ", ")
    let parameterValues: DeclSyntax = """
      \(raw: access)var parameterValues: TangentVector {
        get { TangentVector(\(raw: values)) }
        set {
          \(raw: each { "self.\($0).parameterValues = newValue.\($0)" })
        }
      }
      """
    return [tangent, move, parameterValues]
  }

  public static func expansion(
    of node: AttributeSyntax,
    attachedTo declaration: some DeclGroupSyntax,
    providingExtensionsOf type: some TypeSyntaxProtocol,
    conformingTo protocols: [TypeSyntax],
    in context: some MacroExpansionContext
  ) throws -> [ExtensionDeclSyntax] {
    if protocols.isEmpty { return [] }
    let names = protocols.map(\.trimmedDescription).joined(separator: ", ")
    return [try ExtensionDeclSyntax("extension \(type.trimmed): \(raw: names) {}")]
  }
}

@main
struct NablaPlugin: CompilerPlugin {
  let providingMacros: [Macro.Type] = [ModelMacro.self]
}
