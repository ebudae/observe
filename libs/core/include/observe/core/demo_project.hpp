#pragma once

#include "observe/core/project.hpp"

namespace observe::core {

// Builds a rich multi-group sample project showcasing:
// - Two atomic groups ("Plaza Norte - Manana" & "Plaza Sur - Tarde")
// - Manual camera priors + computed poses
// - All 9 semantic classes including shared InstanceId ("statue-01"), Repetitive arches, and Intermittent van
// - A non-destructive merged group combining both atomic groups
[[nodiscard]] Project create_demo_project();

} // namespace observe::core
