#include "estela/Transforms/Passes.h"

#include "compiler/plugins/target/LLVMCPU/LLVMTargetOptions.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUDialect.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"

namespace mlir::estela {
#define GEN_PASS_DEF_ASSIGNPYNQDEVICESPASS
#include "Passes.h.inc"
} // namespace mlir::estela

using namespace mlir;
using namespace mlir::iree_compiler;

namespace {

IREE::HAL::ExecutableTargetAttr
getPynqCpuExecutableTarget(MLIRContext *context) {
  IREE::HAL::LLVMCPUTargetCLOptions options =
    OptionsFromFlags<IREE::HAL::LLVMCPUTargetCLOptions>::get();
  options.targetTriple = "armv7a-none-linux-gnueabihf";
  // A Cortex-A9, but IREE cannot expand a named 32-bit ARM CPU into its
  // features: with any name but generic it warns. The code generated might be
  // slightly slower.
  options.targetCPU = "generic";
  options.targetCPUFeatures = "+vfp3,+neon";
  IREE::HAL::LLVMTarget target = options.getTargetOptions().target;

  Builder b(context);
  SmallVector<NamedAttribute> config;
  target.storeToConfigAttrs(context, config);
  config.emplace_back(
    b.getStringAttr(IREE::Encoding::kEncodingResolverAttrName),
    IREE::CPU::CPUEncodingResolverAttr::get(context, {})
  );
  if (!target.llvmUkernels.empty()) {
    config.emplace_back(
      b.getStringAttr(kUKernelProviderName),
      IREE::CPU::UKernelProviderAttr::get(context)
    );
  }
  // The format selects the loader at run time.
  StringRef format = target.getLinkEmbedded() ? "embedded-elf-arm_32"
                                              : "system-elf-arm_32";
  return IREE::HAL::ExecutableTargetAttr::get(
    context, b.getStringAttr("llvm-cpu"), b.getStringAttr(format),
    b.getDictionaryAttr(config)
  );
}

struct AssignPynqDevicesPass final
  : estela::impl::AssignPynqDevicesPassBase<AssignPynqDevicesPass> {
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    MLIRContext *context = &getContext();

    // With debug symbols the exported query function gets an unwind table,
    // and on ARM its compact EHABI entry references __aeabi_unwind_cpp_pr0.
    // In an embedded ELF that is an undefined symbol, and IREE's embedded
    // loader refuses any: the module would fail to load on the board.
    const IREE::HAL::LLVMCPUTargetCLOptions &cpuOptions =
      OptionsFromFlags<IREE::HAL::LLVMCPUTargetCLOptions>::get();
    if (cpuOptions.linkEmbedded && cpuOptions.debugSymbols) {
      mlir::emitWarning(mlir::UnknownLoc::get(context))
        << "--iree-llvmcpu-link-embedded=true needs "
           "--iree-llvmcpu-debug-symbols=false on the PYNQ: with debug "
           "symbols the CPU executables import __aeabi_unwind_cpp_pr0, and "
           "the embedded loader won't load them";
    }

    bool hasDevices = moduleOp->hasAttr("hal.device.targets");
    for (auto globalOp : moduleOp.getOps<IREE::Util::GlobalOpInterface>()) {
      hasDevices |= isa<IREE::HAL::DeviceType>(globalOp.getGlobalType());
    }
    if (hasDevices) {
      moduleOp.emitError()
        << "--iree-strela-pynq-arch-params declares the devices, but the "
           "module already declares its own";
      return signalPassFailure();
    }

    Builder b(context);
    auto cpuAttr = IREE::HAL::DeviceTargetAttr::get(
      context, b.getStringAttr("local"),
      b.getDictionaryAttr(b.getNamedAttr("ordinal", b.getIndexAttr(0))),
      {getPynqCpuExecutableTarget(context)}
    );
    auto strelaAttr = IREE::HAL::DeviceAliasAttr::get(context, "strela");
    moduleOp->setAttr(
      "hal.device.targets",
      b.getDictionaryAttr({
        b.getNamedAttr("cpu0", cpuAttr),
        b.getNamedAttr("strela0", strelaAttr),
      })
    );
    moduleOp->setAttr("hal.device.default", b.getStringAttr("cpu0"));
  }
};

} // namespace
