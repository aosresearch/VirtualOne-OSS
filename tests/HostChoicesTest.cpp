// The defaults that depend on the host.
#include "HostChoices.hpp"

#include <cassert>
#include <cstdio>
#include <string_view>

using HostChoices::ChooseHostLink;

int main()
{
    // DMA is the default, a setting wins, and anything but 0 and 1 is not one.
    assert(ChooseHostLink(nullptr).dma);
    assert(!ChooseHostLink("1").dma);
    assert(ChooseHostLink("0").dma);
    assert(ChooseHostLink("").dma == ChooseHostLink(nullptr).dma && ChooseHostLink("2").dma == ChooseHostLink(nullptr).dma);

    // Scripts find the mode by these words, so the default's reason may not name one.
    const std::string_view reason = ChooseHostLink(nullptr).reason;
    assert(reason.find("PIO") == reason.npos && reason.find("DMA") == reason.npos && reason.find("FIFO") == reason.npos);

    assert(std::string_view(HostChoices::HostLinkMode(true)) == "DMA" && std::string_view(HostChoices::HostLinkMode(false)) == "PIO");

    std::puts("PASS host choices");
}
