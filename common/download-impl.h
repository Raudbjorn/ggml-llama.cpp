#pragma once

// Network-independent definitions shared by the two mutually exclusive download implementations.
#include "common.h"
#include "download.h"

#include <cctype>
#include <regex>

// the suffix of the file a download writes until it completes
static const std::string PARTIAL_SUFFIX = ".downloadInProgress";

std::pair<std::string, std::string> common_download_split_repo_tag(const std::string & hf_repo_with_tag) {
    auto parts = string_split<std::string>(hf_repo_with_tag, ':');
    std::string tag = parts.size() > 1 ? parts.back() : "";
    std::string hf_repo = parts[0];
    if (string_split<std::string>(hf_repo, '/').size() != 2) {
        throw std::invalid_argument("error: invalid HF repo format, expected <user>/<model>[:quant]\n");
    }
    return {hf_repo, tag};
}

struct gguf_split_info {
    std::string prefix; // tag included
    std::string tag;
    int index;
    int count;
};

static gguf_split_info get_gguf_split_info(const std::string & path) {
    static const std::regex re_split("^(.+)-([0-9]{5})-of-([0-9]{5})$", std::regex::icase);
    static const std::regex re_tag("[-.]([A-Z0-9_]+)$", std::regex::icase);
    std::smatch m;

    std::string prefix = path;
    if (!string_remove_suffix(prefix, ".gguf")) {
        return {};
    }

    int index = 1;
    int count = 1;

    if (std::regex_match(prefix, m, re_split)) {
        index = std::stoi(m[2].str());
        count = std::stoi(m[3].str());
        prefix = m[1].str();
    }

    std::string tag;
    if (std::regex_search(prefix, m, re_tag)) {
        tag = m[1].str();
        for (char & c : tag) {
            c = std::toupper((unsigned char)c);
        }
    }

    return {std::move(prefix), std::move(tag), index, count};
}

std::string common_download_get_tag(const std::string & path) {
    return get_gguf_split_info(path).tag;
}

static const std::vector<common_download_sidecar> sidecars = {
    { "mmproj", "mmproj",  false, &common_download_opts::download_mmproj, &common_download_hf_plan::mmproj },
    { "mtp",    "mtp-",    true,  &common_download_opts::download_mtp,    &common_download_hf_plan::mtp    },
    { "dflash", "dflash-", true,  &common_download_opts::download_dflash, &common_download_hf_plan::dflash },
    { "eagle3", "eagle3-", true,  &common_download_opts::download_eagle3, &common_download_hf_plan::eagle3 },
    { "dspark", "dspark-", true,  &common_download_opts::download_dspark, &common_download_hf_plan::dspark },
};

const std::vector<common_download_sidecar> & common_download_sidecars() {
    return sidecars;
}

bool common_download_opts_add_sidecar(common_download_opts & opts, const std::string & kind) {
    for (const auto & s : sidecars) {
        if (kind == s.name) {
            opts.*s.opt = true;
            return true;
        }
    }
    return false;
}

std::vector<std::string> common_download_plan_sidecars(const common_download_hf_plan & plan) {
    std::vector<std::string> out;
    for (const auto & s : sidecars) {
        if (!(plan.*s.file).path.empty()) {
            out.emplace_back(s.name);
        }
    }
    return out;
}

std::vector<common_download_partial> common_download_plan_partials(const common_download_hf_plan & plan) {
    std::vector<common_download_partial> out;

    // a file in the cache resolves to its snapshot entry, a file still to download to its blob
    auto add = [&](const std::string & kind, const hf_cache::hf_file & f) {
        if (!f.local_path.empty() && f.local_path != f.final_path) {
            out.push_back({ kind, f.local_path + PARTIAL_SUFFIX });
        }
    };

    for (const auto & f : plan.model_files) {
        add("", f);
    }
    for (const auto & s : sidecars) {
        add(s.name, plan.*s.file);
    }
    return out;
}
