#pragma once

namespace zenovis {
// Does not initialize CUDA. Hardware and camera support are checked at draw time.
bool dlssAvailableInBuild();
}
