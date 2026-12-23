#include "extension_cli.h"

#include <cstdio>
#include <cstdlib>

namespace bnk {

ExtensionCliRegistry & ExtensionCliRegistry::instance() {
    static ExtensionCliRegistry registry;
    return registry;
}

void ExtensionCliRegistry::add(ExtensionCli spec) {
    specs_.push_back(std::move(spec));
}

ExtensionCliTake extension_cli_take(const std::vector<ExtensionCli> & specs, const std::string & arg,
                                    const std::function<bool(std::string &)> & take_value,
                                    std::map<std::string, std::map<std::string, std::string>> & values) {
    if (arg.size() < 2 || arg[0] != '-' || arg[1] != '-') return ExtensionCliTake::NoMatch;
    const std::string rest = arg.substr(2);
    const size_t eq = rest.find('=');
    const std::string flag = eq == std::string::npos ? rest : rest.substr(0, eq);

    // Longest matching prefix wins.
    const ExtensionCli * best = nullptr;
    size_t best_len = 0;
    for (const ExtensionCli & spec : specs) {
        const std::string head = spec.prefix + "-";
        if (flag.size() > head.size() && flag.compare(0, head.size(), head) == 0) {
            if (!best || head.size() > best_len) {
                best = &spec;
                best_len = head.size();
            }
        }
    }
    if (!best) return ExtensionCliTake::NoMatch;

    const std::string name = flag.substr(best_len);
    const ExtensionCliOption * option = nullptr;
    for (const ExtensionCliOption & o : best->options) {
        if (o.name == name) {
            option = &o;
            break;
        }
    }
    if (!option) return ExtensionCliTake::NoMatch;

    if (!option->takes_value) {
        values[best->prefix][name] = "true";
        return ExtensionCliTake::Consumed;
    }
    if (eq != std::string::npos) {
        values[best->prefix][name] = rest.substr(eq + 1);
        return ExtensionCliTake::Consumed;
    }
    std::string value;
    if (!take_value || !take_value(value)) return ExtensionCliTake::MissingValue;
    values[best->prefix][name] = value;
    return ExtensionCliTake::Consumed;
}

void extension_cli_apply_env(const std::vector<ExtensionCli> & specs,
                             std::map<std::string, std::map<std::string, std::string>> & values) {
    for (const ExtensionCli & spec : specs) {
        for (const ExtensionCliOption & option : spec.options) {
            if (!option.env) continue;
            std::map<std::string, std::string> & by_name = values[spec.prefix];
            if (by_name.find(option.name) != by_name.end()) continue;
            const char * v = std::getenv(option.env);
            if (v && *v) by_name[option.name] = v;
        }
    }
}

std::vector<std::unique_ptr<ChonkExtension>> create_extensions(
    const std::vector<ExtensionCli> & specs, const std::map<std::string, std::map<std::string, std::string>> & values,
    const std::set<std::string> & enabled) {
    std::vector<std::unique_ptr<ChonkExtension>> out;
    for (const ExtensionCli & spec : specs) {
        static const std::map<std::string, std::string> empty;
        const auto it = values.find(spec.prefix);
        const std::map<std::string, std::string> & spec_values = it == values.end() ? empty : it->second;
        const bool is_enabled = enabled.count(spec.prefix) > 0;
        if (!is_enabled && !spec_values.empty())
            fprintf(stderr, "bnk: ignoring options for disabled extension '%s' (enable it with --enable-extensions %s)\n",
                    spec.prefix.c_str(), spec.prefix.c_str());
        if (!spec.create) continue;
        std::unique_ptr<ChonkExtension> ext = spec.create(spec_values, is_enabled);
        if (ext) out.push_back(std::move(ext));
    }
    return out;
}

}  // namespace bnk
