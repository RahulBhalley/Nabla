// github.com/pytorch/examples/reinforcement_learning: REINFORCE (reinforce.py) and
// actor-critic (actor_critic.py) on CartPole.
//
//   scripts/swiftw run NablaReinforce -c release      # NABLA_ALGORITHM=reinforce (default)
//   NABLA_ALGORITHM=actor_critic scripts/swiftw run NablaReinforce -c release
//
// There is no gym here, so CartPole-v1 is written below from its standard published physics
// (Barto, Sutton and Anderson 1983, with the constants Gymnasium uses). The random numbers
// differ from PyTorch's and Gymnasium's, so episodes do not match the originals one for one.
import Foundation
import ExampleSupport
import Nabla

/// CartPole-v1: push a cart left (0) or right (1) to keep the pole on it upright.
struct CartPole {
  static let rewardThreshold = 475.0
  static let maximumSteps = 500

  private var generator: SeededGenerator
  private var x = 0.0
  private var velocity = 0.0
  private var angle = 0.0
  private var angularVelocity = 0.0
  private var steps = 0

  init(seed: UInt64) { generator = SeededGenerator(seed: seed) }

  private var observation: [Float] {
    [Float(x), Float(velocity), Float(angle), Float(angularVelocity)]
  }

  mutating func reset() -> [Float] {
    x = Double.random(in: -0.05..<0.05, using: &generator)
    velocity = Double.random(in: -0.05..<0.05, using: &generator)
    angle = Double.random(in: -0.05..<0.05, using: &generator)
    angularVelocity = Double.random(in: -0.05..<0.05, using: &generator)
    steps = 0
    return observation
  }

  /// One Euler step of 0.02 s. Every step earns 1, the last one included.
  mutating func step(_ action: Int) -> (state: [Float], reward: Double, done: Bool) {
    let gravity = 9.8
    let poleMass = 0.1
    let totalMass = 1.0 + poleMass
    let halfLength = 0.5
    let poleMassLength = poleMass * halfLength
    let force = action == 1 ? 10.0 : -10.0
    let interval = 0.02

    let cosine = cos(angle)
    let sine = sin(angle)
    let temp = (force + poleMassLength * angularVelocity * angularVelocity * sine) / totalMass
    let angularAcceleration =
      (gravity * sine - cosine * temp)
      / (halfLength * (4.0 / 3.0 - poleMass * cosine * cosine / totalMass))
    let acceleration = temp - poleMassLength * angularAcceleration * cosine / totalMass

    x += interval * velocity
    velocity += interval * acceleration
    angle += interval * angularVelocity
    angularVelocity += interval * angularAcceleration
    steps += 1

    let terminated = abs(x) > 2.4 || abs(angle) > 12 * 2 * Double.pi / 360
    return (observation, 1, terminated || steps >= Self.maximumSteps)
  }
}

/// torch.nn.Linear starts weights and bias uniform in +-1/sqrt(inputs).
func linear(_ inputs: Int, _ outputs: Int, using generator: inout SeededGenerator) -> Dense {
  var layer = Dense(inputs: inputs, outputs: outputs, using: &generator)
  let limit = 1 / Double(inputs).squareRoot()
  layer.weight = .randomUniform([inputs, outputs], low: -limit, high: limit, using: &generator)
  layer.bias = .randomUniform([outputs], low: -limit, high: limit, using: &generator)
  return layer
}

/// Discounted returns, normalised with the sample standard deviation as `torch.std` is.
func normalizedReturns(_ rewards: [Double], gamma: Double) -> [Float] {
  var total = 0.0
  var returns: [Float] = []
  for reward in rewards.reversed() {
    total = reward + gamma * total
    returns.append(Float(total))
  }
  returns.reverse()
  let count = Float(returns.count)
  let mean = returns.reduce(0, +) / count
  let squares = returns.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
  let deviation = (squares / (count - 1)).squareRoot()
  return returns.map { ($0 - mean) / (deviation + Float.ulpOfOne) }
}

/// Draws 0 or 1 from two probabilities.
func sample(_ probabilities: [Float], using generator: inout SeededGenerator) -> Int {
  Float.random(in: 0..<1, using: &generator) < probabilities[0] ? 0 : 1
}

protocol Agent {
  mutating func selectAction(_ state: [Float]) -> Int
  /// Learns from the episode just played and forgets it.
  mutating func finishEpisode(rewards: [Double], gamma: Double)
}

// MARK: - REINFORCE

@Model
struct Policy {
  var affine1: Dense
  var affine2: Dense

  /// Action scores. `mask` is the dropout mask of the 128 hidden values, before the ReLU.
  @differentiable(reverse, wrt: self)
  func scores(_ states: Tensor<Float>, mask: Tensor<Float>) -> Tensor<Float> {
    let hidden = affine1(states, mode: .training) * withoutDerivative(at: mask)
    return affine2(hidden.relu(), mode: .training)
  }

  /// `-log probability of the action taken * return`, summed over the episode.
  @differentiable(reverse, wrt: self)
  func loss(
    _ states: Tensor<Float>, mask: Tensor<Float>, taken: Tensor<Float>, returns: Tensor<Float>
  ) -> Tensor<Float> {
    let logProbabilities = scores(states, mask: mask).logSoftmax()
    let chosen = (logProbabilities * withoutDerivative(at: taken)).sum(axes: [1])
    return -(chosen * withoutDerivative(at: returns)).sum()
  }
}

/// The original stays in training mode, so dropout (p = 0.6) also acts while playing. The
/// gradient needs the same masks as the actions did, and `Dropout` cannot repeat a mask, so
/// the masks are drawn and kept here.
struct Reinforce: Agent {
  static let hidden = 128
  static let dropout: Float = 0.6

  var policy: Policy
  var optimizer: Adam<Policy>
  var generator: SeededGenerator
  var states: [Float] = []
  var masks: [Float] = []
  var actions: [Int32] = []

  init(seed: UInt64) {
    var generator = SeededGenerator(seed: seed)
    policy = Policy(
      affine1: linear(4, Self.hidden, using: &generator),
      affine2: linear(Self.hidden, 2, using: &generator))
    optimizer = Adam(for: policy, learningRate: 1e-2)
    self.generator = generator
  }

  mutating func selectAction(_ state: [Float]) -> Int {
    var mask: [Float] = []
    for _ in 0..<Self.hidden {
      let dropped = Float.random(in: 0..<1, using: &generator) < Self.dropout
      mask.append(dropped ? 0 : 1 / (1 - Self.dropout))
    }
    let probabilities = policy.scores(
      Tensor(shape: [1, 4], values: state), mask: Tensor(shape: [1, Self.hidden], values: mask)
    ).softmax().values
    let action = sample(probabilities, using: &generator)
    states += state
    masks += mask
    actions.append(Int32(action))
    return action
  }

  mutating func finishEpisode(rewards: [Double], gamma: Double) {
    let count = actions.count
    let x = Tensor<Float>(shape: [count, 4], values: states)
    let mask = Tensor<Float>(shape: [count, Self.hidden], values: masks)
    let taken: Tensor<Float> = oneHot(Tensor<Int32>(shape: [count], values: actions), classes: 2)
    let returns = Tensor<Float>(shape: [count], values: normalizedReturns(rewards, gamma: gamma))
    let (_, gradient) = valueWithGradient(at: policy) {
      $0.loss(x, mask: mask, taken: taken, returns: returns).item()
    }
    optimizer.update(&policy, with: gradient)
    states = []
    masks = []
    actions = []
  }
}

// MARK: - Actor-critic

/// Actor and critic in one model.
@Model
struct ActorCriticPolicy {
  var affine1: Dense
  var actionHead: Dense
  var valueHead: Dense

  @differentiable(reverse, wrt: self)
  func actionScores(_ states: Tensor<Float>) -> Tensor<Float> {
    actionHead(affine1(states, mode: .training).relu(), mode: .training)
  }

  /// Actor loss plus the critic's smooth L1 loss, both summed over the episode.
  /// `returns` is `[steps, 1]`.
  @differentiable(reverse, wrt: self)
  func loss(
    _ states: Tensor<Float>, taken: Tensor<Float>, returns: Tensor<Float>
  ) -> Tensor<Float> {
    let hidden = affine1(states, mode: .training).relu()
    let logProbabilities = actionHead(hidden, mode: .training).logSoftmax()
    let values = valueHead(hidden, mode: .training)
    let chosen = (logProbabilities * withoutDerivative(at: taken)).sum(axes: [1])
    // The actor treats the critic's value as a constant.
    let advantage = withoutDerivative(at: returns - values)
    let steps = withoutDerivative(at: advantage.shape[0])
    let actorLoss = -(chosen * withoutDerivative(at: advantage.reshaped(to: [steps]))).sum()
    let criticLoss = smoothL1Loss(values, withoutDerivative(at: returns), reduction: .sum)
    return actorLoss + criticLoss
  }
}

struct ActorCritic: Agent {
  var policy: ActorCriticPolicy
  var optimizer: Adam<ActorCriticPolicy>
  var generator: SeededGenerator
  var states: [Float] = []
  var actions: [Int32] = []

  init(seed: UInt64) {
    var generator = SeededGenerator(seed: seed)
    policy = ActorCriticPolicy(
      affine1: linear(4, 128, using: &generator),
      actionHead: linear(128, 2, using: &generator),
      valueHead: linear(128, 1, using: &generator))
    optimizer = Adam(for: policy, learningRate: 3e-2)
    self.generator = generator
  }

  mutating func selectAction(_ state: [Float]) -> Int {
    let probabilities = policy.actionScores(Tensor(shape: [1, 4], values: state)).softmax().values
    let action = sample(probabilities, using: &generator)
    states += state
    actions.append(Int32(action))
    return action
  }

  mutating func finishEpisode(rewards: [Double], gamma: Double) {
    let count = actions.count
    let x = Tensor<Float>(shape: [count, 4], values: states)
    let taken: Tensor<Float> = oneHot(Tensor<Int32>(shape: [count], values: actions), classes: 2)
    let returns = Tensor<Float>(shape: [count, 1], values: normalizedReturns(rewards, gamma: gamma))
    // The parameters have not changed since the actions were chosen, so running the episode
    // again as one batch gives the same probabilities and values.
    let (_, gradient) = valueWithGradient(at: policy) {
      $0.loss(x, taken: taken, returns: returns).item()
    }
    optimizer.update(&policy, with: gradient)
    states = []
    actions = []
  }
}

// MARK: - Training

/// Plays and learns until the running reward passes CartPole's threshold.
func train(_ agent: inout some Agent, in environment: inout CartPole) {
  let gamma = 0.99
  let logInterval = 10
  var runningReward = 10.0
  var episode = 0
  while true {
    episode += 1
    var state = environment.reset()
    var rewards: [Double] = []
    var episodeReward = 0.0
    var lastStep = 0
    // Don't loop forever while learning.
    for t in 1..<10000 {
      lastStep = t
      let action = agent.selectAction(state)
      let (next, reward, done) = environment.step(action)
      state = next
      rewards.append(reward)
      episodeReward += reward
      if done { break }
    }

    runningReward = 0.05 * episodeReward + (1 - 0.05) * runningReward
    agent.finishEpisode(rewards: rewards, gamma: gamma)
    board.scalar("reward/episode", Float(episodeReward), step: episode)
    board.scalar("reward/running", Float(runningReward), step: episode)
    if episode % logInterval == 0 {
      print(
        "Episode \(episode)\tLast reward: \(String(format: "%.2f", episodeReward))"
          + "\tAverage reward: \(String(format: "%.2f", runningReward))")
    }
    if runningReward > CartPole.rewardThreshold {
      print(
        "Solved! Running reward is now \(runningReward) and the last episode runs to \(lastStep)"
          + " time steps!")
      break
    }
  }
}

setlinebuf(stdout)
nonisolated(unsafe) let board = try Board("Reinforce")
nonisolated(unsafe) var globalStep = 0
let seed: UInt64 = 543
let algorithm = ProcessInfo.processInfo.environment["NABLA_ALGORITHM"] ?? "reinforce"
var environment = CartPole(seed: seed)
switch algorithm {
case "reinforce":
  var agent = Reinforce(seed: seed)
  train(&agent, in: &environment)
case "actor_critic":
  var agent = ActorCritic(seed: seed)
  train(&agent, in: &environment)
default:
  print("NABLA_ALGORITHM must be reinforce or actor_critic, not \(algorithm)")
  exit(1)
}
