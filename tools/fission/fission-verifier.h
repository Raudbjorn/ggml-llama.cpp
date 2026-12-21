#pragma once

// Code block extraction and execution verifier for Coding Mode Best-of-N + repair.

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fission {

struct CodeBlock {
    std::string lang;
    std::string code;
};

struct VerifyResult {
    bool ran = false;
    bool passed = false;
    int exit_code = -1;
    std::string output;
    std::string code;
};

inline std::vector<CodeBlock> extract_code_blocks(const std::string & text) {
    std::vector<CodeBlock> blocks;
    std::istringstream iss(text);
    std::string line;
    bool in_fence = false;
    std::string fence_marker;
    std::string current_lang;
    std::ostringstream current_code;

    while (std::getline(iss, line)) {
        std::string trimmed = line;
        while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\t')) {
            trimmed.erase(trimmed.begin());
        }
        if (!in_fence) {
            if (trimmed.rfind("```", 0) == 0) {
                in_fence = true;
                size_t ticks = 0;
                while (ticks < trimmed.size() && trimmed[ticks] == '`') {
                    ++ticks;
                }
                fence_marker.assign(ticks, '`');
                current_lang = trimmed.substr(ticks);
                while (!current_lang.empty() && std::isspace(static_cast<unsigned char>(current_lang.back()))) {
                    current_lang.pop_back();
                }
                while (!current_lang.empty() && std::isspace(static_cast<unsigned char>(current_lang.front()))) {
                    current_lang.erase(current_lang.begin());
                }
                current_code.str("");
                current_code.clear();
            }
        } else {
            if (trimmed.rfind(fence_marker, 0) == 0 && trimmed.size() >= fence_marker.size()) {
                bool only_ticks_and_ws = true;
                for (size_t i = fence_marker.size(); i < trimmed.size(); ++i) {
                    if (trimmed[i] != '`' && !std::isspace(static_cast<unsigned char>(trimmed[i]))) {
                        only_ticks_and_ws = false;
                        break;
                    }
                }
                if (only_ticks_and_ws) {
                    blocks.push_back({ current_lang, current_code.str() });
                    in_fence = false;
                    continue;
                }
            }
            current_code << line << "\n";
        }
    }
    if (in_fence) {
        const std::string trailing = current_code.str();
        if (!trailing.empty()) {
            blocks.push_back({ current_lang, trailing });
        }
    }
    return blocks;
}

inline std::string pick_primary_code_block(const std::string & text) {
    const auto blocks = extract_code_blocks(text);
    if (!blocks.empty()) {
        const CodeBlock * best_cpp = nullptr;
        for (const auto & b : blocks) {
            std::string lang = b.lang;
            for (char & c : lang) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            if (lang == "cpp" || lang == "c++" || lang == "cc" || lang == "cxx" || lang == "c") {
                if (!best_cpp || b.code.size() > best_cpp->code.size()) {
                    best_cpp = &b;
                }
            }
        }
        if (best_cpp) {
            return best_cpp->code;
        }
        const CodeBlock * best = &blocks[0];
        for (const auto & b : blocks) {
            if (b.code.size() > best->code.size()) {
                best = &b;
            }
        }
        return best->code;
    }
    // Fallback: if the model emitted raw source without markdown fences,
    // preserve the complete trimmed text so unfenced C++17 (including leading
    // #define directives or main() without #include) can be compiled.
    size_t b = 0;
    while (b < text.size() && std::isspace(static_cast<unsigned char>(text[b]))) {
        ++b;
    }
    size_t e = text.size();
    while (e > b && std::isspace(static_cast<unsigned char>(text[e - 1]))) {
        --e;
    }
    return text.substr(b, e - b);
}

inline std::string shell_single_quote(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('\'');
    for (char c : s) {
        if (c == '\'') {
            out.append("'\\''");
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

inline std::string replace_all(std::string s, const std::string & from, const std::string & to) {
    if (from.empty()) {
        return s;
    }
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

inline bool is_env_assignment_token(const std::string & tok) {
    const size_t eq = tok.find('=');
    if (eq == std::string::npos || eq == 0) {
        return false;
    }
    const unsigned char first = static_cast<unsigned char>(tok[0]);
    if (!(std::isalpha(first) || first == '_')) {
        return false;
    }
    for (size_t i = 1; i < eq; ++i) {
        const unsigned char ch = static_cast<unsigned char>(tok[i]);
        if (!(std::isalnum(ch) || ch == '_')) {
            return false;
        }
    }
    return true;
}

inline std::string path_basename(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

inline bool has_parent_dir_segment(const std::string & path) {
    size_t start = 0;
    while (start <= path.size()) {
        const size_t slash = path.find('/', start);
        const std::string seg = (slash == std::string::npos)
            ? path.substr(start)
            : path.substr(start, slash - start);
        if (seg == "..") {
            return true;
        }
        if (slash == std::string::npos) {
            break;
        }
        start = slash + 1;
    }
    return false;
}

inline bool is_bundled_verify_script_path(const std::string & path) {
    if (path.empty() || has_parent_dir_segment(path)) {
        return false;
    }
    static const std::string suffix = "/scripts/fission-verify.sh";
    const bool path_matches =
        path == "scripts/fission-verify.sh" ||
        path == "./scripts/fission-verify.sh" ||
        (path.size() >= suffix.size() &&
         path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0);
    if (!path_matches) {
        return false;
    }
#if defined(__unix__) || defined(__APPLE__)
    char resolved_buf[4096];
    if (realpath(path.c_str(), resolved_buf) != nullptr) {
        const std::string resolved(resolved_buf);
        if (resolved.size() < suffix.size() ||
            resolved.compare(resolved.size() - suffix.size(), suffix.size(), suffix) != 0) {
            return false;
        }
        std::ifstream ifs(resolved);
        if (!ifs) {
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string body = oss.str();
        if (body.find("bwrap") == std::string::npos ||
            body.find("--unshare-all") == std::string::npos) {
            return false;
        }
    }
#endif
    return true;
}

inline bool is_root_path_arg(const std::string & p) {
    if (p.empty()) {
        return false;
    }
    for (char c : p) {
        if (c != '/') {
            return false;
        }
    }
    return true;
}

inline bool is_hardened_bwrap_args(const std::vector<std::string> & tokens, size_t bwrap_idx) {
    bool has_unshare_all = false;
    bool has_die_with_parent = false;
    for (size_t i = bwrap_idx + 1; i < tokens.size(); ++i) {
        const std::string & tok = tokens[i];
        if (tok == "--") {
            break;
        }
        if (tok == "--unshare-all") {
            has_unshare_all = true;
        } else if (tok == "--die-with-parent") {
            has_die_with_parent = true;
        } else if (tok == "--share-net") {
            return false;
        } else if (tok == "--bind" || tok == "--bind-try" ||
                   tok == "--dev-bind" || tok == "--dev-bind-try") {
            if (i + 2 >= tokens.size()) {
                return false;
            }
            if (is_root_path_arg(tokens[i + 1]) || is_root_path_arg(tokens[i + 2])) {
                return false;
            }
            i += 2;
        } else if (tok == "--ro-bind" || tok == "--ro-bind-try" ||
                   tok == "--symlink" || tok == "--setenv") {
            if (i + 2 >= tokens.size()) {
                return false;
            }
            i += 2;
        } else if (tok == "--chdir" || tok == "--tmpfs" || tok == "--proc" ||
                   tok == "--dev" || tok == "--dir" || tok == "--remount-ro" ||
                   tok == "--size" || tok == "--unsetenv" || tok == "--hostname") {
            if (i + 1 >= tokens.size()) {
                return false;
            }
            i += 1;
        }
    }
    return has_unshare_all && has_die_with_parent;
}

// Returns true when verify_cmd is a simple command invoking the bundled
// scripts/fission-verify.sh wrapper or a hardened bwrap command without shell
// chaining, redirection, or command substitution.
inline bool is_sandboxed_verify_cmd(const std::string & verify_cmd) {
    std::vector<std::string> tokens;
    std::string cur;
    bool in_single = false;
    bool in_double = false;
    bool escaped = false;

    for (size_t i = 0; i < verify_cmd.size(); ++i) {
        const char c = verify_cmd[i];
        if (escaped) {
            cur.push_back(c);
            escaped = false;
            continue;
        }
        if (c == '\\' && !in_single) {
            escaped = true;
            continue;
        }
        if (c == '\'' && !in_double) {
            in_single = !in_single;
            continue;
        }
        if (c == '"' && !in_single) {
            in_double = !in_double;
            continue;
        }
        if (!in_single && !in_double) {
            if (c == ';' || c == '&' || c == '|' || c == '`' || c == '$' ||
                c == '<' || c == '>' || c == '(' || c == ')' || c == '\n' || c == '\r') {
                return false;
            }
            if (std::isspace(static_cast<unsigned char>(c))) {
                if (!cur.empty()) {
                    tokens.push_back(std::move(cur));
                    cur.clear();
                }
                continue;
            }
        } else if (in_double && (c == '`' || c == '$')) {
            return false;
        }
        cur.push_back(c);
    }
    if (in_single || in_double || escaped) {
        return false;
    }
    if (!cur.empty()) {
        tokens.push_back(std::move(cur));
    }

    size_t idx = 0;
    while (idx < tokens.size() && is_env_assignment_token(tokens[idx])) {
        ++idx;
    }
    if (idx < tokens.size() && path_basename(tokens[idx]) == "env") {
        ++idx;
        while (idx < tokens.size() && is_env_assignment_token(tokens[idx])) {
            ++idx;
        }
        if (idx < tokens.size() && tokens[idx] == "--") {
            ++idx;
        }
    }
    bool via_shell = false;
    if (idx < tokens.size()) {
        const std::string base = path_basename(tokens[idx]);
        if (base == "bash" || base == "sh") {
            via_shell = true;
            ++idx;
            if (idx < tokens.size() && tokens[idx] == "--") {
                ++idx;
            } else if (idx < tokens.size() && !tokens[idx].empty() && tokens[idx][0] == '-') {
                // Reject shell flags like -c that execute arbitrary inline shell code.
                return false;
            }
        }
    }
    if (idx >= tokens.size()) {
        return false;
    }
    if (is_bundled_verify_script_path(tokens[idx])) {
        return true;
    }
    if (!via_shell && path_basename(tokens[idx]) == "bwrap") {
        return is_hardened_bwrap_args(tokens, idx);
    }
    return false;
}

inline VerifyResult run_verify_cmd(const std::string & verify_cmd_template, const std::string & candidate_text, int timeout_sec = 90) {
    VerifyResult res;
    res.code = pick_primary_code_block(candidate_text);
    if (res.code.empty()) {
        res.ran = true;
        res.passed = false;
        res.exit_code = 2;
        res.output = "No fenced code block found in candidate response.";
        return res;
    }

#if defined(__unix__) || defined(__APPLE__)
    std::string temp_dir = "/tmp";
    if (const char * env_tmp = std::getenv("TMPDIR")) {
        if (env_tmp[0] != '\0') {
            temp_dir = env_tmp;
        }
    }
    while (temp_dir.size() > 1 && temp_dir.back() == '/') {
        temp_dir.pop_back();
    }
    const std::string tmpl_str = (temp_dir == "/" ? "/" : temp_dir + "/") + "llama-fission-cand-XXXXXX";
    std::vector<char> tmpl(tmpl_str.begin(), tmpl_str.end());
    tmpl.push_back('\0');
    const int fd = mkstemp(tmpl.data());
    if (fd < 0) {
        res.ran = false;
        res.output = "Failed to create temp file for verification.";
        return res;
    }
    close(fd);
    const std::string path(tmpl.data());
    {
        std::ofstream ofs(path, std::ios::binary);
        ofs << res.code;
        if (!ofs.good()) {
            std::remove(path.c_str());
            res.ran = false;
            res.output = "Failed to write candidate source to temp file.";
            return res;
        }
    }

    const std::string quoted_path = shell_single_quote(path);
    std::string cmd = replace_all(verify_cmd_template, "\"{file}\"", quoted_path);
    cmd = replace_all(cmd, "'{file}'", quoted_path);
    cmd = replace_all(cmd, "{file}", quoted_path);
    if (cmd == verify_cmd_template) {
        cmd += " " + quoted_path;
    }
    std::ostringstream full_cmd;
    full_cmd << "timeout --kill-after=2 " << timeout_sec << " bash -c " << shell_single_quote(cmd) << " 2>&1";

    FILE * pipe = popen(full_cmd.str().c_str(), "r");
    if (!pipe) {
        std::remove(path.c_str());
        res.ran = false;
        res.output = "Failed to execute verifier command.";
        return res;
    }

    char buf[4096];
    std::string out;
    bool truncated = false;
    while (fgets(buf, sizeof(buf), pipe) != nullptr) {
        if (!truncated) {
            out.append(buf);
            if (out.size() > 16384) {
                out.resize(16384);
                out.append("\n[verifier output truncated]\n");
                truncated = true;
            }
        }
    }
    const int status = pclose(pipe);
    std::remove(path.c_str());

    res.ran = true;
    if (status != -1 && WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else {
        res.exit_code = -1;
    }
    res.passed = (res.exit_code == 0);
    res.output = std::move(out);
    return res;
#else
    (void) verify_cmd_template;
    (void) timeout_sec;
    res.ran = false;
    res.output = "Execution verifier is only supported on POSIX systems.";
    return res;
#endif
}

} // namespace fission
