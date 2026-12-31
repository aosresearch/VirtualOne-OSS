#include "Irq.hpp"
#include "Mmio.hpp"
#include "Uart.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

// Exercise the real transmitter without bringing up a board's MMIO address space.
Types::Status Mmio::Register(const Region&)
{
    return Types::Status::Ok;
}

static void Check(bool ok, const char* message)
{
    if (ok) return;
    std::fprintf(stderr, "FAIL UART budget: %s\n", message);
    std::exit(1);
}

static void WriteFifo()
{
    Types::Status status;
    Uart::Write(Uart::SE_GENI_TX_FIFO, 0x0a454443, Types::AccessSize::Word, status); // CDE\n
    Check(Types::IsOk(status) && Uart::BytesTransmitted() == 4, "guest TX accounting");
}

static void RunCase(const char* value, std::size_t limit)
{
    // Each process owns one cumulative stdout budget, even across reset and restore.
    const pid_t child = fork();
    Check(child >= 0, "fork");
    if (child != 0)
    {
        int status = 0;
        Check(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              value ? value : "default");
        return;
    }

    const char* name = "DM2Q_UART_MAX_STDOUT_BYTES";
    Check((value ? setenv(name, value, 1) : unsetenv(name)) == 0, "environment");
    FILE* capture = std::tmpfile();
    Check(capture && dup2(fileno(capture), STDOUT_FILENO) >= 0, "capture stdout");

    Check(Types::IsOk(Irq::Initialise()), "IRQ init");
    // The console writes synchronously before the worker starts.
    Uart::WriteConsole("ab", 2);

    auto config = Uart::DefaultConfig();
    config.registerMmio = false;
    Check(Types::IsOk(Uart::Initialise(config)), "UART init");
    Uart::SavedState saved{};
    Uart::SaveState(saved);
    WriteFifo();
    Uart::Flush();
    Uart::Reset();
    Check(Uart::RestoreState(saved), "restore");

    const std::string bulk(limit > 0 && limit < 32 ? 32 : (16u << 20) + 1, 'x');
    Uart::WriteConsole(bulk.data(), static_cast<Types::U32>(bulk.size()));
    Uart::Flush();
    WriteFifo();
    Uart::Shutdown();
    Irq::Shutdown();

    std::string expected = "abCDE\n" + bulk + "CDE\n";
    if (limit != 0)
    {
        expected.resize(limit);
        expected += "[dm2q] UART stdout budget reached; suppressing further console output\n";
    }
    std::rewind(capture);
    std::string actual(expected.size(), '\0');
    Check(std::fread(actual.data(), 1, actual.size(), capture) == actual.size() && actual == expected &&
              std::fgetc(capture) == EOF && !std::ferror(capture),
          "payload prefix and exactly one suppression notice when capped");
    std::fclose(capture);
    std::exit(0);
}

int main()
{
    RunCase("1", 1); // synchronous truncation
    RunCase("6", 6); // exactly at the FIFO flush boundary
    RunCase("9", 9); // partway through an asynchronous write after rewind
    RunCase(nullptr, 16u << 20);
    RunCase("0oops", 16u << 20);
    RunCase("0", 0);
    std::puts("PASS UART stdout budget");
}
