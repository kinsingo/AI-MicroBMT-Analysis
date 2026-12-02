#include "classification_multiCore_wait.cpp"

int main(int argc, char* argv[]) {
    auto adapter = std::make_shared<Classification_Implementation_MultiCore_Wait>();
    return AI_BMT_GUI_CALLER::call_BMT_GUI_For_Single_Task(argc, argv, adapter);
}
