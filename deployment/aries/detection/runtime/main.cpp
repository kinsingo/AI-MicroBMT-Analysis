#include "ai_bmt_gui_caller.h"
#include "task_modules.h"

int main(int argc, char* argv[]) {
    return AI_BMT_GUI_CALLER::call_BMT_GUI_For_Single_Task(argc, argv, createObjectDetectionModule());
}
