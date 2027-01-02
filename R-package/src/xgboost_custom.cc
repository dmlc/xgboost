/**
 * Copyright 2015-2027, XGBoost Contributors
 * @brief R-specific logging for libxgboost.
 */

#include <R_ext/Print.h>      // for REprintf, Rprintf
#include <dmlc/logging.h>     // for CustomLogMessage
#include <xgboost/logging.h>  // for ConsoleLogger

#include <string>  // for string

// redirect the messages to R's console.
namespace dmlc {
void CustomLogMessage::Log(const std::string& msg) { Rprintf("%s\n", msg.c_str()); }
}  // namespace dmlc

namespace xgboost {
ConsoleLogger::~ConsoleLogger() {
  if (cur_verbosity_ == LogVerbosity::kIgnore || cur_verbosity_ <= GlobalVerbosity()) {
    if (cur_verbosity_ == LogVerbosity::kWarning) {
      REprintf("%s\n", log_stream_.str().c_str());
    } else {
      dmlc::CustomLogMessage::Log(log_stream_.str());
    }
  }
}
}  // namespace xgboost
