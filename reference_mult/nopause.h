/* Force-included when building the reference SINGLE.exe so that the final
   "Press any key..." does not block automated runs. The original sources are untouched. */
#include <conio.h>
#define _getch() 0
