#pragma once

#include "core/runtime.h"

namespace moonbright {
namespace pagemold {
namespace core {

using stream_event_handle_t = void*;

// Launch a stream-ordered host callback using the active runtime backend.
umd::Status stream_launch_host_func(CUstream stream, void (*fn)(void*), void* user_data);

// Event helpers for stream-ordered pending reuse on the fast path.
umd::Status stream_event_create(stream_event_handle_t* out_event);
umd::Status stream_event_record(stream_event_handle_t event, CUstream stream);
umd::Status stream_event_query(stream_event_handle_t event, bool* out_ready);
void stream_event_destroy(stream_event_handle_t event);

// Return backend runtime error string for logging.
const char* stream_last_error_string();
const char* stream_peek_error_string();

}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
