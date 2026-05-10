#pragma once
#include <string>

// ==========================================
// 1. 日志级别与接口
// ==========================================
enum class LogLevel {
    DEBUG = 0,
    INFO,
    WARN,
    ERROR,
    CRITICAL
};

// 初始化：传入 log 文件路径
void GlobalLoggerInit(const std::string& log_file_path = "");

// 核心打印函数 (对外隐藏实现)
void LogInternal(LogLevel level, const char* file, int line, const char* fmt, ...);

// ==========================================
// 2. 宏定义 (自动拼接 LOG_TAG)
// ==========================================

// 如果 .cc 文件没定义 TAG，默认为空
#ifndef LOG_TAG
#define LOG_TAG ""
#endif

// 编译期字符串拼接：LOG_TAG fmt -> "[NVIDIA] " "Init"
#ifdef NDEBUG
    #define LOG_DEBUG(fmt, ...) do {} while(0)
#else
    #define LOG_DEBUG(fmt, ...) LogInternal(LogLevel::DEBUG, __FILE__, __LINE__, LOG_TAG fmt, ##__VA_ARGS__)
#endif

#define LOG_INFO(fmt, ...)     LogInternal(LogLevel::INFO,     __FILE__, __LINE__, LOG_TAG fmt, ##__VA_ARGS__)
#define LOG_WARN(fmt, ...)     LogInternal(LogLevel::WARN,     __FILE__, __LINE__, LOG_TAG fmt, ##__VA_ARGS__)
#define LOG_ERROR(fmt, ...)    LogInternal(LogLevel::ERROR,    __FILE__, __LINE__, LOG_TAG fmt, ##__VA_ARGS__)
#define LOG_CRITICAL(fmt, ...) LogInternal(LogLevel::CRITICAL, __FILE__, __LINE__, LOG_TAG fmt, ##__VA_ARGS__)

// 性能计时宏
#include <chrono>
#include <iostream>
#define PROFILE_CALL(x) \
    do { \
        auto start = std::chrono::high_resolution_clock::now(); \
        x; \
        auto end = std::chrono::high_resolution_clock::now(); \
        long long dur = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count(); \
        LOG_INFO("Profile: %s took %lld us", #x, dur); \
    } while (0)