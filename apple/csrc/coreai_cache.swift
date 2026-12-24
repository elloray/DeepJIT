import CoreAI
import Foundation

// Called in the Python host so the cache has the same app identity as AIModel.load.
// The path points to an already verified source asset, never a cache directory.
@_cdecl("deep_jit_invalidate_ane_specialization")
public func invalidateANESpecialization(_ path: UnsafePointer<CChar>) -> Int32 {
    let source = URL(fileURLWithPath: String(cString: path), isDirectory: true)
    do {
        try AIModelCache.default.deleteEntry(
            for: source, options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        return 0
    } catch {
        let detail = error as NSError
        return Int32(clamping: detail.code == 0 ? -1 : detail.code)
    }
}
