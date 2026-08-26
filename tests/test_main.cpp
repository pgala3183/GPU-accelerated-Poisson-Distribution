#include <gtest/gtest.h>

#include "grid.hpp"

// Placeholder tests to prove the GoogleTest wiring compiles and runs.
// Real solver tests will replace these.

TEST(Skeleton, VersionIsNotEmpty) {
    EXPECT_STRNE(poisson::version(), "");
}

TEST(Skeleton, GridDefaults) {
    poisson::Grid g;
    EXPECT_EQ(g.nx, 0);
    EXPECT_EQ(g.ny, 0);
    EXPECT_DOUBLE_EQ(g.dx, 0.0);
    EXPECT_DOUBLE_EQ(g.dy, 0.0);
}
