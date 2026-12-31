#include "../src/NetStack.cpp"
#include <cassert>

int main()
{
    Types::U8 tcp[TCP_HEADER_BYTES + 4] = {};
    tcp[TCP_HEADER_BYTES] = TCP_OPTION_MSS;
    tcp[TCP_HEADER_BYTES + 1] = 4;
    Runtime runtime{};
    gRuntime = &runtime;
    TcpFlow flow{};
    flow.state = TcpState::Established;
    flow.guestWindow = 256;
    flow.toGuest.resize(129);
    PumpToGuest(flow, {});
    assert(flow.sentBytes == 0);
    flow.guestMss = ParseMss(tcp, sizeof(tcp));
    assert(flow.guestMss == DEFAULT_SEGMENT_BYTES);
    PumpToGuest(flow, {});
    assert(flow.sentBytes == 129);
    tcp[TCP_HEADER_BYTES + 3] = 63;
    assert(ParseMss(tcp, sizeof(tcp)) == DEFAULT_SEGMENT_BYTES);
    tcp[TCP_HEADER_BYTES + 3] = 64;
    assert(ParseMss(tcp, sizeof(tcp)) == 64);
}
