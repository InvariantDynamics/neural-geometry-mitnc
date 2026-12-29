#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char * kLlamaCppCommit =
    "6ea215d171fd31df943bf1ac8227129f2b963160";
constexpr const char * kCaptureSchema =
    "sno.neural_geometry_llama_cpp_tomography_adapter_capture.v1";

struct adapter_args {
    fs::path sentinel_fixture;
    fs::path output_dir;
    std::vector<int> layers;
    bool authorized = false;
};

struct sentinel {
    std::string id;
    std::string text;
};

struct token_row {
    std::string sentinel_id;
    std::uint64_t offset = 0;
    std::uint64_t length = 0;
};

struct capture_state {
    std::set<std::string> requested_tensor_names;
    std::map<std::string, std::vector<float>> vectors;
    std::string error;
    std::int64_t hidden_size = 0;
};

std::string json_escape(const std::string & value) {
    std::ostringstream out;
    for (const unsigned char ch : value) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20) {
                    const char hex[] = "0123456789abcdef";
                    out << "\\u00" << hex[ch >> 4] << hex[ch & 0x0f];
                } else {
                    out << static_cast<char>(ch);
                }
        }
    }
    return out.str();
}

std::vector<int> parse_layers(const std::string & value) {
    std::vector<int> layers;
    std::set<int> seen;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (item.empty()) {
            throw std::runtime_error("--layers contains an empty item");
        }
        std::size_t consumed = 0;
        const int layer = std::stoi(item, &consumed);
        if (consumed != item.size() || layer < 0 || !seen.insert(layer).second) {
            throw std::runtime_error("--layers must contain unique non-negative integers");
        }
        layers.push_back(layer);
    }
    if (layers.empty()) {
        throw std::runtime_error("--layers is required");
    }
    return layers;
}

std::vector<char *> parse_adapter_args(
    int argc,
    char ** argv,
    adapter_args & parsed,
    std::vector<std::string> & forwarded_storage) {
    forwarded_storage.push_back(argv[0]);
    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        if (arg == "--authorize-adapter-capture") {
            parsed.authorized = true;
            continue;
        }
        if (arg == "--sentinel-fixture" || arg == "--output-dir" || arg == "--layers") {
            if (++index >= argc) {
                throw std::runtime_error(arg + " requires a value");
            }
            const std::string value = argv[index];
            if (arg == "--sentinel-fixture") {
                parsed.sentinel_fixture = value;
            } else if (arg == "--output-dir") {
                parsed.output_dir = value;
            } else {
                parsed.layers = parse_layers(value);
            }
            continue;
        }
        forwarded_storage.push_back(arg);
    }
    std::vector<char *> forwarded;
    forwarded.reserve(forwarded_storage.size());
    for (std::string & arg : forwarded_storage) {
        forwarded.push_back(arg.data());
    }
    return forwarded;
}

bool has_git_ancestor(fs::path path) {
    path = fs::absolute(path);
    while (!path.empty()) {
        if (fs::exists(path / ".git")) {
            return true;
        }
        if (path == path.root_path()) {
            break;
        }
        path = path.parent_path();
    }
    return false;
}

std::string read_binary_text(const fs::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open sentinel text file: " + path.string());
    }
    return std::string(
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>());
}

std::vector<sentinel> load_sentinels(const fs::path & fixture_dir) {
    std::ifstream index(fixture_dir / "sentinels.tsv");
    if (!index) {
        throw std::runtime_error("sentinel fixture must contain sentinels.tsv");
    }
    std::vector<sentinel> rows;
    std::set<std::string> ids;
    std::string line;
    while (std::getline(index, line)) {
        const std::size_t tab = line.find('\t');
        if (tab == std::string::npos || line.find('\t', tab + 1) != std::string::npos) {
            throw std::runtime_error("each sentinels.tsv row must be: sentinel_id<TAB>filename");
        }
        const std::string id = line.substr(0, tab);
        const fs::path filename = line.substr(tab + 1);
        if (id.empty() || filename.empty() || filename.is_absolute() ||
            filename.string().find("..") != std::string::npos || !ids.insert(id).second) {
            throw std::runtime_error("invalid or duplicate sentinel fixture row");
        }
        rows.push_back({id, read_binary_text(fixture_dir / filename)});
    }
    if (rows.empty()) {
        throw std::runtime_error("sentinel fixture is empty");
    }
    return rows;
}

std::string tensor_name_for_hidden_state(int hf_index, int model_layer_count) {
    if (hf_index == 0) {
        return "embd";
    }
    if (hf_index == model_layer_count) {
        return "result_norm";
    }
    if (hf_index > 0 && hf_index < model_layer_count) {
        return "l_out-" + std::to_string(hf_index - 1);
    }
    throw std::runtime_error("requested hidden-state index is outside this model");
}

bool capture_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & state = *static_cast<capture_state *>(user_data);
    const std::string name = tensor->name;
    if (ask) {
        return state.requested_tensor_names.count(name) != 0;
    }
    if (state.requested_tensor_names.count(name) == 0) {
        return true;
    }
    if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != state.hidden_size ||
        tensor->ne[1] < 1 || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        state.error = "captured tensor has unexpected dtype or shape: " + name;
        return false;
    }
    std::vector<float> vector(static_cast<std::size_t>(state.hidden_size));
    const std::size_t offset =
        static_cast<std::size_t>(tensor->ne[1] - 1) * tensor->nb[1];
    ggml_backend_tensor_get(tensor, vector.data(), offset, vector.size() * sizeof(float));
    state.vectors[name] = std::move(vector);
    return true;
}

void write_manifest(
    const fs::path & path,
    const common_params & params,
    const adapter_args & adapter,
    const std::vector<sentinel> & sentinels,
    const std::vector<token_row> & token_rows,
    std::int64_t hidden_size,
    const std::vector<std::string> & tensor_names) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot write adapter capture manifest");
    }
    out << "{\n"
        << "  \"schema_version\": \"" << kCaptureSchema << "\",\n"
        << "  \"llama_cpp_commit\": \"" << kLlamaCppCommit << "\",\n"
        << "  \"producer\": \"llama_cpp_public_cb_eval\",\n"
        << "  \"backend_mode\": \"configured_by_common_params\",\n"
        << "  \"model_path_recorded\": \"" << json_escape(params.model.path) << "\",\n"
        << "  \"raw_prompt_text_persisted\": false,\n"
        << "  \"authorized_capture\": true,\n"
        << "  \"token_file\": {\"path\": \"token_ids.i32le\", \"dtype\": \"<i4\"},\n"
        << "  \"hidden_state_file\": {\"path\": \"hidden_states.f32le\", "
        << "\"dtype\": \"<f4\", \"shape\": [" << sentinels.size() << ", "
        << adapter.layers.size() << ", " << hidden_size << "], "
        << "\"axis_order\": [\"prompt\", \"layer\", \"hidden_dimension\"]},\n";
    out << "  \"layer_indices\": [";
    for (std::size_t i = 0; i < adapter.layers.size(); ++i) {
        if (i) out << ", ";
        out << adapter.layers[i];
    }
    out << "],\n  \"tensor_names\": [";
    for (std::size_t i = 0; i < tensor_names.size(); ++i) {
        if (i) out << ", ";
        out << "\"" << json_escape(tensor_names[i]) << "\"";
    }
    out << "],\n  \"token_rows\": [\n";
    for (std::size_t i = 0; i < token_rows.size(); ++i) {
        const auto & row = token_rows[i];
        out << "    {\"sentinel_id\": \"" << json_escape(row.sentinel_id)
            << "\", \"offset\": " << row.offset << ", \"length\": " << row.length << "}";
        out << (i + 1 == token_rows.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
}

void print_usage(int, char ** argv) {
    std::cerr
        << "usage: " << argv[0]
        << " --model MODEL.gguf --sentinel-fixture DIR --layers CSV"
        << " --output-dir OUTSIDE_GIT_DIR --authorize-adapter-capture"
        << " [--rpc HOST:PORT --gpu-layers N --split-mode layer --tensor-split ...]\n";
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        adapter_args adapter;
        std::vector<std::string> forwarded_storage;
        std::vector<char *> forwarded =
            parse_adapter_args(argc, argv, adapter, forwarded_storage);

        // This guard intentionally precedes common_params_parse: parsing --rpc can
        // register a remote backend, so an unauthorized invocation must stop first.
        if (!adapter.authorized) {
            throw std::runtime_error(
                "adapter capture blocked; pass --authorize-adapter-capture only under separate authority");
        }
        if (adapter.sentinel_fixture.empty() || adapter.output_dir.empty() || adapter.layers.empty()) {
            print_usage(argc, argv);
            throw std::runtime_error("sentinel fixture, output directory, and layers are required");
        }
        if (has_git_ancestor(adapter.output_dir)) {
            throw std::runtime_error("capture output directory must be outside Git");
        }

        common_params params;
        params.n_predict = 0;
        params.warmup = false;
        common_init();
        if (!common_params_parse(
                static_cast<int>(forwarded.size()),
                forwarded.data(),
                params,
                LLAMA_EXAMPLE_COMMON,
                print_usage)) {
            return 2;
        }
        if (params.model.path.empty()) {
            throw std::runtime_error("--model is required");
        }

        llama_backend_init();
        llama_numa_init(params.numa);
        llama_model_params model_params = common_model_params_to_llama(params);
        llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);
        if (model == nullptr) {
            throw std::runtime_error("failed to load model");
        }

        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int model_layer_count = llama_model_n_layer(model);
        const std::int64_t hidden_size = llama_model_n_embd(model);
        std::vector<std::string> tensor_names;
        for (const int layer : adapter.layers) {
            tensor_names.push_back(tensor_name_for_hidden_state(layer, model_layer_count));
        }
        const std::vector<sentinel> sentinels = load_sentinels(adapter.sentinel_fixture);

        fs::create_directories(adapter.output_dir);
        const fs::path token_path = adapter.output_dir / "token_ids.i32le";
        const fs::path hidden_path = adapter.output_dir / "hidden_states.f32le";
        const fs::path capture_manifest_path =
            adapter.output_dir / "adapter_capture_manifest.json";
        if (fs::exists(token_path) || fs::exists(hidden_path) || fs::exists(capture_manifest_path)) {
            llama_model_free(model);
            llama_backend_free();
            throw std::runtime_error("refusing to overwrite an existing capture package");
        }
        std::ofstream token_out(token_path, std::ios::binary);
        std::ofstream hidden_out(hidden_path, std::ios::binary);
        if (!token_out || !hidden_out) {
            throw std::runtime_error("cannot create capture tensor files");
        }

        std::vector<token_row> token_rows;
        std::uint64_t token_offset = 0;
        for (const sentinel & row : sentinels) {
            const std::vector<llama_token> tokens =
                common_tokenize(vocab, row.text, false, false);
            if (tokens.empty()) {
                throw std::runtime_error("sentinel tokenized to an empty sequence: " + row.id);
            }
            token_rows.push_back({row.id, token_offset, tokens.size()});
            token_offset += tokens.size();
            token_out.write(
                reinterpret_cast<const char *>(tokens.data()),
                static_cast<std::streamsize>(tokens.size() * sizeof(llama_token)));

            capture_state state;
            state.hidden_size = hidden_size;
            state.requested_tensor_names.insert(tensor_names.begin(), tensor_names.end());
            llama_context_params ctx_params = common_context_params_to_llama(params);
            ctx_params.n_ctx = std::max<std::uint32_t>(32, tokens.size());
            ctx_params.n_batch = tokens.size();
            ctx_params.n_ubatch = tokens.size();
            ctx_params.embeddings = false;
            ctx_params.cb_eval = capture_callback;
            ctx_params.cb_eval_user_data = &state;
            llama_context * ctx = llama_init_from_model(model, ctx_params);
            if (ctx == nullptr) {
                throw std::runtime_error("failed to create capture context");
            }
            llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
            for (std::size_t position = 0; position < tokens.size(); ++position) {
                common_batch_add(batch, tokens[position], position, {0}, false);
            }
            batch.logits[batch.n_tokens - 1] = true;
            const int decode_status = llama_decode(ctx, batch);
            llama_batch_free(batch);
            llama_free(ctx);
            if (decode_status != 0 || !state.error.empty()) {
                throw std::runtime_error(
                    state.error.empty() ? "llama_decode failed during capture" : state.error);
            }
            for (const std::string & tensor_name : tensor_names) {
                const auto found = state.vectors.find(tensor_name);
                if (found == state.vectors.end()) {
                    throw std::runtime_error("required graph tensor was not observed: " + tensor_name);
                }
                hidden_out.write(
                    reinterpret_cast<const char *>(found->second.data()),
                    static_cast<std::streamsize>(found->second.size() * sizeof(float)));
            }
        }
        token_out.close();
        hidden_out.close();
        write_manifest(
            capture_manifest_path,
            params,
            adapter,
            sentinels,
            token_rows,
            hidden_size,
            tensor_names);
        llama_model_free(model);
        llama_backend_free();
        std::cout << "capture complete; run the Python package finalizer before equivalence evaluation\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "ng-llama-tomography-adapter: " << error.what() << '\n';
        return 1;
    }
}
