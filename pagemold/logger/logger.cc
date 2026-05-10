#include "logger.h"
#include <cstdarg>
#include <vector>
#include <cstdio>

// === SPDLOG 具体实现 (只在这里出现) ===
#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

// 映射 LogLevel 到 spdlog::level
static spdlog::level::level_enum ToSpdLevel(LogLevel level) {
    switch (level) {
        case LogLevel::DEBUG:    return spdlog::level::debug;
        case LogLevel::INFO:     return spdlog::level::info;
        case LogLevel::WARN:     return spdlog::level::warn;
        case LogLevel::ERROR:    return spdlog::level::err;
        case LogLevel::CRITICAL: return spdlog::level::critical;
        default:                 return spdlog::level::info;
    }
}

void GlobalLoggerInit(const std::string& log_file_path) {
    try {
        std::vector<spdlog::sink_ptr> sinks;

        // 1. 控制台 Sink (带颜色)
        auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
        // 设置颜色模式：
        // %^ ... %$ 包围的区域会变色
        // [%n] 是 logger 名字 (我们下面设为 PageMold)
        // %v 是具体消息 (包含了我们的 [NVIDIA] tag)
        console_sink->set_pattern("[%H:%M:%S.%e] [%^%l%$] [%s:%#] %v");
        // 如果你希望 INFO 是绿色，WARN 是黄色，ERROR 是红色，spdlog 默认就是这样的
        
        sinks.push_back(console_sink);

        // 2. 文件 Sink (如果路径不为空)
        if (!log_file_path.empty()) {
            auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file_path, true);
            // 文件里通常不需要颜色代码，保持纯文本
            file_sink->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%l] [%s:%#] %v");
            sinks.push_back(file_sink);
        }

        // 3. 创建 Logger
        auto logger = std::make_shared<spdlog::logger>("PageMold", sinks.begin(), sinks.end());
        
        // 设置全局级别，让 flush 策略更激进一点，防止 Crash 时丢日志
        logger->set_level(spdlog::level::trace);
        logger->flush_on(spdlog::level::err); 

        // 注册为默认 logger
        spdlog::set_default_logger(logger);

    } catch (const spdlog::spdlog_ex& ex) {
        fprintf(stderr, "Logger Init Failed: %s\n", ex.what());
    }
}

void LogInternal(LogLevel level, const char* file, int line, const char* fmt, ...) {
    // 缓冲区：4KB 对于单行日志足够了，栈上分配速度快
    char buffer[4096];
    
    // 1. C 风格格式化
    va_list args;
    va_start(args, fmt);
    // vsnprintf 会自动处理 buffer overflow，返回需要的长度
    int n = vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);

    if (n < 0) return; // Encoding error

    // 2. 传递给 spdlog
    // SPDLOG_FUNCTION 宏在不同编译器下可能为空，这里我们依赖 Logger.h 传进来的 file/line
    spdlog::source_loc loc{file, line, SPDLOG_FUNCTION};
    
    // 调用 default logger
    // 注意：buffer 已经是格式化好的字符串，所以不要再用 spdlog 的 fmt 格式化能力
    spdlog::default_logger_raw()->log(loc, ToSpdLevel(level), buffer);
}