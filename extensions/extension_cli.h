#pragma once
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "chonk_extension.h"

namespace bnk {

// One CLI option owned by an extension: --<prefix>-<name>[=value| value].
struct ExtensionCliOption {
    std::string name;             // unprefixed suffix, e.g. "manifest"
    bool takes_value = true;
    const char * env = nullptr;   // fallback environment variable (CLI wins)
};

// An extension's CLI contribution. The main CLI matches args against the
// declared options generically and hands create() the resolved values keyed
// by unprefixed option name; it never learns what they mean. Specs are
// discovered via ExtensionCliRegistry below (extensions self-register before
// main); main code iterates specs() and never names an extension.
struct ExtensionCli {
    std::string prefix;
    std::vector<ExtensionCliOption> options;
    std::function<std::unique_ptr<ChonkExtension>(const std::map<std::string, std::string> &, bool)> create;
};

// Discovery registry: extension translation units self-register their spec
// during static initialization (before main); main code iterates specs()
// and never names an extension. The function-local static makes add()
// safe to call from other TUs' static initializers.
class ExtensionCliRegistry {
public:
    static ExtensionCliRegistry & instance();
    void add(ExtensionCli spec);
    const std::vector<ExtensionCli> & specs() const { return specs_; }
private:
    std::vector<ExtensionCli> specs_;
};

// One static instance of this in each extension TU registers that
// extension's spec before main. (The extension OBJECT library below
// guarantees the TU is linked in even though nothing references it.)
struct ExtensionCliRegistrar {
    explicit ExtensionCliRegistrar(ExtensionCli spec) { ExtensionCliRegistry::instance().add(std::move(spec)); }
};

enum class ExtensionCliTake { NoMatch, Consumed, MissingValue };

// If arg is --<prefix>-<name>[=value] for a declared option (longest matching
// prefix wins), records it in values[prefix][name] and returns Consumed,
// pulling the following token through take_value when the option takes a
// value and no '=' was given (returns MissingValue if take_value fails).
// Flag options (takes_value=false) record "true". NoMatch otherwise (the
// caller reports the unknown argument itself).
ExtensionCliTake extension_cli_take(const std::vector<ExtensionCli> & specs, const std::string & arg,
                                    const std::function<bool(std::string &)> & take_value,
                                    std::map<std::string, std::map<std::string, std::string>> & values);

// Fill unset options from their declared env vars (non-empty values only).
void extension_cli_apply_env(const std::vector<ExtensionCli> & specs,
                             std::map<std::string, std::map<std::string, std::string>> & values);

// Run each spec's factory over its resolved values and whether its prefix was
// enabled; nullptrs are skipped. Options given for a disabled extension warn.
std::vector<std::unique_ptr<ChonkExtension>> create_extensions(
    const std::vector<ExtensionCli> & specs, const std::map<std::string, std::map<std::string, std::string>> & values,
    const std::set<std::string> & enabled);

}  // namespace bnk
