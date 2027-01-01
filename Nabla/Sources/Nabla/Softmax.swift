extension Tensor where Element: FloatingElement {
  /// log(softmax(x)) along `axis`, computed without overflow.
  @differentiable(reverse)
  public func logSoftmax(axis: Int = -1) -> Tensor {
    let axis = normalized(axis: axis)
    var kept = shape
    kept[axis] = 1
    let shifted = self - max(axis: axis).reshaped(to: kept)
    let total = shifted.exp().summed(to: kept)
    return shifted - total.log()
  }

  @differentiable(reverse)
  public func softmax(axis: Int = -1) -> Tensor { logSoftmax(axis: axis).exp() }

  @derivative(of: logSoftmax)
  @usableFromInline
  func vjpLogSoftmax(axis: Int) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let axis = normalized(axis: axis)
    let value = logSoftmax(axis: axis)
    var kept = shape
    kept[axis] = 1
    return (value, { v in
      let v = v.expanded(to: value.shape)
      return v - value.exp() * v.summed(to: kept)
    })
  }

  @derivative(of: softmax)
  @usableFromInline
  func vjpSoftmax(axis: Int) -> (value: Tensor, pullback: (Tensor) -> Tensor) {
    let axis = normalized(axis: axis)
    let value = softmax(axis: axis)
    var kept = shape
    kept[axis] = 1
    return (value, { v in
      let v = v.expanded(to: value.shape)
      return value * (v - (v * value).summed(to: kept))
    })
  }
}
