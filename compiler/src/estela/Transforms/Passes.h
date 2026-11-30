#ifndef ESTELA_TRANSFORMS_PASSES_H_
#define ESTELA_TRANSFORMS_PASSES_H_

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Pass/Pass.h"

namespace mlir::estela {

#define GEN_PASS_DECL
#include "Passes.h.inc" // IWYU pragma: export

#define GEN_PASS_REGISTRATION
#include "Passes.h.inc" // IWYU pragma: export

// The flags AssignPynqDevicesPass does the equivalent of. Given with
// --iree-strela-pynq-arch-params they would be ignored, so the plugin rejects
// them when it activates: before IREE reads them, which a pass would be too
// late for.
inline constexpr llvm::StringLiteral pynqArchFlags[] = {
  "iree-hal-target-device",/*=cpu0=local[0]*/
  "iree-hal-target-backends",/*the older way to set the devices*/
  "iree-hal-default-device",/*cpu0*/
  "iree-hal-local-target-device-backends",/*=llvm-cpu*/
  "iree-llvmcpu-target-triple",/*=armv7a-none-linux-gnueabihf*/
  "iree-llvmcpu-target-cpu",/*=cortex-a9*/
  "iree-llvmcpu-target-cpu-features",/*=+vfp3,+neon*/
};

} // namespace mlir::estela

#endif // ESTELA_TRANSFORMS_PASSES_H_
