import IOKit

/// How busy the GPU is right now, in percent, as Activity Monitor reports it. It counts every
/// program using the GPU. Nil if the system does not say.
public func gpuUsage() -> Int? {
  var iterator: io_iterator_t = 0
  guard
    IOServiceGetMatchingServices(
      kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &iterator) == KERN_SUCCESS
  else { return nil }
  defer { IOObjectRelease(iterator) }
  let service = IOIteratorNext(iterator)
  guard service != 0 else { return nil }
  defer { IOObjectRelease(service) }
  let property = IORegistryEntryCreateCFProperty(
    service, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0)
  let statistics = property?.takeRetainedValue() as? [String: Any]
  return statistics?["Device Utilization %"] as? Int
}
