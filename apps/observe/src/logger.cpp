#include "logger.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef _DEBUG
#include <crtdbg.h>
#endif
#endif

namespace observe::app {

namespace {

std::mutex g_log_mutex;
std::ofstream g_log_file;
std::filesystem::path g_log_path;

std::string timestamp_now() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << ms.count();
    return oss.str();
}

const char* level_tag(LogLevel level) {
    switch (level) {
        case LogLevel::Info: return "INFO";
        case LogLevel::Warn: return "WARN";
        case LogLevel::Error: return "ERROR";
        case LogLevel::Crash: return "CRASH";
    }
    return "INFO";
}

#ifdef _WIN32
LONG WINAPI unhandled_exception_handler(EXCEPTION_POINTERS* info) {
    std::ostringstream oss;
    oss << "Unhandled Windows SEH exception! Code=0x" << std::hex << std::uppercase;
    if (info && info->ExceptionRecord) {
        oss << info->ExceptionRecord->ExceptionCode
            << " Address=0x" << reinterpret_cast<uintptr_t>(info->ExceptionRecord->ExceptionAddress);
    } else {
        oss << "UNKNOWN";
    }
    log_message(LogLevel::Crash, oss.str());
    return EXCEPTION_EXECUTE_HANDLER;
}

#ifdef _DEBUG
int crt_report_hook(int report_type, char* message, int* return_value) {
    if (report_type == _CRT_ASSERT || report_type == _CRT_ERROR) {
        std::string msg = message ? message : "(null CRT message)";
        while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) msg.pop_back();
        log_message(LogLevel::Crash, std::string("CRT Assert/Error: ") + msg);
    }
    if (return_value) *return_value = 0;
    return 0; // Allow normal CRT handling after logging
}
#endif
#endif

void signal_handler(int sig) {
    log_message(LogLevel::Crash, "Fatal signal received: " + std::to_string(sig));
    std::_Exit(128 + sig);
}

void terminate_handler() {
    std::string detail = "std::terminate called";
    if (auto ep = std::current_exception()) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            detail += std::string(": ") + e.what();
        } catch (...) {
            detail += ": unknown C++ exception";
        }
    }
    log_message(LogLevel::Crash, detail);
    std::_Exit(1);
}

} // namespace

void init_logging(const std::filesystem::path& log_file_path) {
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_log_path = log_file_path;
        g_log_file.open(log_file_path, std::ios::out | std::ios::app);
    }

    std::set_terminate(terminate_handler);
    std::signal(SIGABRT, signal_handler);
    std::signal(SIGSEGV, signal_handler);
    std::signal(SIGFPE, signal_handler);
    std::signal(SIGILL, signal_handler);

#ifdef _WIN32
    SetUnhandledExceptionFilter(unhandled_exception_handler);
#ifdef _DEBUG
    _CrtSetReportHook(crt_report_hook);
#endif
#endif

    log_message(LogLevel::Info, "=== Observe session started (log: " + log_file_path.string() + ") ===");
}

void shutdown_logging() {
    log_message(LogLevel::Info, "=== Observe session ended cleanly ===");
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (g_log_file.is_open()) {
        g_log_file.flush();
        g_log_file.close();
    }
}

void log_message(LogLevel level, std::string_view message) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    const std::string line = "[" + timestamp_now() + "] [" + level_tag(level) + "] " + std::string(message);
    if (g_log_file.is_open()) {
        g_log_file << line << '\n';
        g_log_file.flush();
    }
    std::cerr << line << '\n';
    std::cerr.flush();
}

std::filesystem::path current_log_file_path() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_log_path;
}

} // namespace observe::app
