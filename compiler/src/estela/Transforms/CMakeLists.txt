iree_tablegen_library(
  NAME
    PassesIncGen
  TD_FILE
    "Passes.td"
  OUTS
    # One token: IREE's OUTS parser takes the first non-flag as the file name.
    --gen-pass-decls --name=Estela Passes.h.inc
)

iree_cc_library(
  NAME
    Transforms
  HDRS
    "Passes.h"
  SRCS
    "AssignPynqDevicesPass.cpp"
    "AssignTopologyPass.cpp"
    "ConvertLinalgToStrelaPass.cpp"
    "ConvertToStrelaABIPass.cpp"
    "LinkExecutablesPass.cpp"
    "PinBatchToOnePass.cpp"
    "StrelaOverlapLastTilePass.cpp"
    "StrelaSelectLoweringStrategyPass.cpp"
    "StrelaWidenOperandsPass.cpp"
    "TransferWrapPass.cpp"
  INCLUDES
    # Passes.h.inc lands next to the sources in the build tree and is included
    # by bare name; PUBLIC so consumers of Passes.h inherit the path.
    "${CMAKE_CURRENT_BINARY_DIR}"
  DEPS
    ::PassesIncGen
    iree::..::..::compiler::src::estela::defs
    iree::..::..::compiler::src::estela::StrelaIR::IR
    iree::..::..::compiler::src::estela::Utils::Utils
    iree::compiler::Codegen::Dialect::CPU::IR::IREECPUDialect
    iree::compiler::Codegen::Dialect::Codegen::IR::IREECodegenDialect
    iree::compiler::Codegen::Utils
    iree::compiler::Dialect::Encoding::IR
    iree::compiler::Dialect::Flow::IR
    iree::compiler::Dialect::HAL::IR
    iree::compiler::Dialect::Stream::IR
    iree::compiler::Dialect::TensorExt::IR
    iree::compiler::Dialect::Util::IR
    iree::compiler::Utils
    iree::compiler::plugins::target::LLVMCPU::LLVMTargetOptions
    MLIRAffineDialect
    MLIRArithDialect
    MLIRArithUtils
    MLIRFuncDialect
    MLIRIR
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRLinalgUtils
    MLIRMemRefDialect
    MLIRPass
    MLIRSCFDialect
    MLIRSupport
    MLIRTensorDialect
    MLIRTosaTransforms
    MLIRTransformUtils
    MLIRTransforms
  PUBLIC
)

add_subdirectory(tests)
