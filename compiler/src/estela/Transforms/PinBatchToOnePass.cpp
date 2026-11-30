#include "estela/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/Transforms/Passes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::estela {
#define GEN_PASS_DEF_PINBATCHTOONEPASS
#include "Passes.h.inc"
} // namespace mlir::estela

using namespace mlir;

namespace {

// NOTE(Diego): this pass changes the semantics of the input and it is just here
// as a works around for a probable IREE bug.

struct PinBatchToOnePass final
  : estela::impl::PinBatchToOnePassBase<PinBatchToOnePass> {
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
      if (!funcOp.isPublic() || funcOp.isExternal()) continue;

      SmallVector<Type> argTypes;
      for (BlockArgument arg : funcOp.getArguments()) {
        auto type = dyn_cast<RankedTensorType>(arg.getType());
        if (type && type.getRank() > 0 && type.isDynamicDim(0)) {
          SmallVector<int64_t> shape(type.getShape());
          shape[0] = 1;
          arg.setType(type.clone(shape));
        }
        argTypes.push_back(arg.getType());
      }
      funcOp.setFunctionType(FunctionType::get(
        &getContext(), argTypes, funcOp.getFunctionType().getResults()
      ));
    }

    // The ops still have the dynamic batch: carry the static one through them
    // and into the results.
    OpPassManager inferShapes(ModuleOp::getOperationName());
    tosa::TosaInferShapesPassOptions inferOptions;
    inferOptions.convertFunctionBoundaries = true;
    inferShapes.addNestedPass<func::FuncOp>(
      tosa::createTosaInferShapesPass(inferOptions)
    );
    if (failed(runPipeline(inferShapes, moduleOp))) {
      return signalPassFailure();
    }
  }
};

} // namespace
