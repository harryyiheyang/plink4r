// What the core asks of the program it runs in (R, Python, a C++ program): how an error leaves it, and whether the user
// wants to stop. Without a hook an error is a std::runtime_error and nothing interrupts. The hooks are set once, before
// any other call.
#ifndef PLINK4R_HOST_H
#define PLINK4R_HOST_H

#include <cctype>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace plink4r {

struct HostHooks {
  void (*raise)(const std::string& message) = nullptr;  // throws the program's own exception
  void (*check_interrupt)() = nullptr;                  // throws when the user asked to stop; called from the main thread
};
inline HostHooks& host_hooks() { static HostHooks h; return h; }

inline void check_interrupt() { if (host_hooks().check_interrupt) host_hooks().check_interrupt(); }

// The arguments of stop(): the text up to and with the next conversion of `format` is moved to `out`, the conversion
// carried out on the value whatever its integer or floating type is; %s takes a std::string or a C string.
inline void format_next(std::string& out, const char*& f, std::string* spec) {
  for (; *f; ++f) {
    if (*f != '%') { out += *f; continue; }
    if (f[1] == '%') { out += '%'; ++f; continue; }
    const char* e = f + 1;
    while (*e && !std::isalpha(static_cast<unsigned char>(*e))) ++e;
    if (spec) spec->assign(f, e);
    f = *e ? e + 1 : e;
    return;
  }
}
template <class T>
void format_value(std::string& out, std::string spec, char conversion, const T& v) {
  char b[64];
  if constexpr (std::is_integral<T>::value) std::snprintf(b, sizeof b, (spec + "lld").c_str(), static_cast<long long>(v));
  else std::snprintf(b, sizeof b, (spec + conversion).c_str(), static_cast<double>(v));
  out += b;
}
inline void format_value(std::string& out, const std::string&, char, const std::string& v) { out += v; }
inline void format_value(std::string& out, const std::string&, char, const char* v) { out += v; }

template <class... A>
std::string format_text(const char* format, const A&... a) {
  std::string out, spec;
  const char* f = format;
  ((format_next(out, f, &spec), format_value(out, spec, f > format ? f[-1] : 'g', a)), ...);
  format_next(out, f, nullptr);
  return out;
}

// Ends the call with an error.
[[noreturn]] inline void stop(const std::string& message) {
  if (host_hooks().raise) host_hooks().raise(message);
  throw std::runtime_error(message);
}
template <class A, class... B>
[[noreturn]] void stop(const char* format, const A& a, const B&... b) { stop(format_text(format, a, b...)); }

}  // namespace plink4r
#endif
