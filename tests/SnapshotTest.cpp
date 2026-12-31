#include "SnapshotHarness.hpp"

int main()
{
    RunSnapshotTests(TestDirectory());
    std::puts("PASS snapshots");
}
