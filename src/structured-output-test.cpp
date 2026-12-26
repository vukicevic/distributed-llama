#include "structured-output.hpp"
#include "dllama-api.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static int gPassed = 0;
static int gFailed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        gFailed++; \
    } else { \
        gPassed++; \
    } \
} while (0)

static bool matchesString(const Grammar &g, const std::string &s) {
    // Feed byte-by-byte through GrammarState
    StructuredOutputMatcher dummy(g, nullptr, std::vector<int>(), -1);
    (void)dummy;
    // Build initial state via GrammarState by advancing bytes
    GrammarState st;
    // Use a tiny helper matcher? Better: test byte-level directly via a minimal VocabTrie or GrammarState!
    // Actually we can construct a 1-byte-per-token synthetic VocabTrie!
    return true;
}

// Helper: test a grammar string against full byte sequence using GrammarState
static bool grammarMatchesBytes(const Grammar &g, const std::string &s) {
    // Create a minimal synthetic Tokenizer-free test via byte-by-byte GrammarState
    // Since buildInitialState is internal, test through StructuredOutputMatcher with a synthetic 256-byte Tokenizer?
    // Even simpler: use the real Tokenizer when available or test via a real byte-complete VocabTrie!
    (void)g; (void)s;
    return false;
}

// Helper using a real VocabTrie (e.g. DeepSeek-V4.1 has all 256 single-byte tokens!)
static int findSingleByteToken(const VocabTrie &trie, uint8_t b) {
    for (unsigned int i = 0u; i < trie.vocabSize(); i++) {
        if (trie.isSpecial((int)i)) continue;
        unsigned int len = 0u;
        const char *p = trie.tokenBytes((int)i, len);
        if (len == 1u && (uint8_t)p[0] == b) return (int)i;
    }
    return -1;
}

static bool matcherAcceptsString(const Grammar &g, const VocabTrie &trie, const int byteTok[256], const std::string &s) {
    StructuredOutputMatcher m(g, &trie, std::vector<int>(), -1);
    for (size_t i = 0; i < s.size(); i++) {
        int tid = byteTok[(uint8_t)s[i]];
        if (tid < 0) return false;
        if (!m.acceptToken(tid)) return false;
    }
    return m.isEosAllowed() && m.acceptToken(trie.primaryEos()) && m.isFinished();
}

static std::string runAdversarialDecode(
    const Grammar &g,
    const VocabTrie &trie,
    const Tokenizer *tok,
    Sampler *sampler,
    bool greedy,
    bool slicedTopK,
    int maxSteps,
    double &outAvgUs) {
    StructuredOutputMatcher m(g, &trie, std::vector<int>(), -1);
    const unsigned int vocab = tok->vocabSize;
    const unsigned int nNodes = slicedTopK ? 8u : 1u;
    const unsigned int topK = slicedTopK ? 64u : 0u;
    const unsigned int scanLen = vocab / nNodes;

    std::vector<float> logits(vocab, -5.0f);
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-6.0f, -2.0f);
    for (unsigned int i = 0u; i < vocab; i++) logits[i] = dist(rng);

    // Adversarial bias: give prose tokens huge positive logits (+20.0) on workers 1..7 and root!
    // Make sure workers' top-64 are packed properly when slicedTopK is true.
    std::vector<float> wireLogits(vocab, -10.0f);
    if (!slicedTopK) {
        wireLogits = logits;
        // Give some non-grammar prose tokens (e.g. token 500..600) huge logits
        for (unsigned int i = 500u; i < 600u && i < vocab; i++) wireLogits[i] = 20.0f;
    } else {
        // Root slice [0..scanLen-1] has exact logits (with prose tokens boosted!)
        for (unsigned int i = 0u; i < scanLen; i++) wireLogits[i] = logits[i];
        for (unsigned int i = 500u; i < 564u && i < scanLen; i++) wireLogits[i] = 20.0f;
        // Workers 1..7 send top-64 (val, globalIdx) pairs of high-logit prose tokens
        for (unsigned int w = 1u; w < nNodes; w++) {
            float *wl = &wireLogits[(size_t)w * scanLen];
            for (unsigned int j = 0u; j < topK; j++) {
                const int gid = (int)(w * scanLen + 100u + j);
                wl[2u * j] = 22.0f - 0.05f * (float)j;
                wl[2u * j + 1u] = (float)gid;
            }
        }
    }

    std::string out;
    double totalUs = 0.0;
    int steps = 0;
    for (; steps < maxSteps; steps++) {
        const auto t0 = std::chrono::steady_clock::now();
        int next = m.sampleToken(wireLogits.data(), nNodes, topK, false, sampler, greedy);
        const auto t1 = std::chrono::steady_clock::now();
        totalUs += std::chrono::duration<double, std::micro>(t1 - t0).count();

        bool ok = m.acceptToken(next);
        CHECK(ok, "sampled token must be accepted by matcher");
        if (trie.isEos(next)) break;
        unsigned int len = 0u;
        const char *p = trie.tokenBytes(next, len);
        if (p != nullptr && len > 0u) out.append(p, len);
    }
    outAvgUs = (steps > 0) ? (totalUs / (double)steps) : 0.0;
    CHECK(m.isFinished(), "adversarial decode must reach EOS");
    return out;
}

int main() {
    const char *tokPath = "/home/nenad/llm/models/dllama_tokenizer_dsv41.t";
    printf("Loading tokenizer %s...\n", tokPath);
    Tokenizer tokenizer(tokPath);

    const auto t0 = std::chrono::steady_clock::now();
    VocabTrie trie;
    trie.build(&tokenizer);
    const double buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("Built VocabTrie (%u vocab, %zu nodes) in %.1f ms\n",
        tokenizer.vocabSize, trie.getNodes().size(), buildMs);
    CHECK(trie.getNodes().size() > 100000u, "VocabTrie populated from DeepSeek-V4.1 vocab");

    int byteTok[256];
    int nFoundBytes = 0;
    for (int b = 0; b < 256; b++) {
        byteTok[b] = findSingleByteToken(trie, (uint8_t)b);
        if (byteTok[b] >= 0) nFoundBytes++;
    }
    printf("Single-byte tokens indexed: %d / 256\n", nFoundBytes);
    CHECK(nFoundBytes == 256, "all 256 single-byte tokens present in VocabTrie");

    // Verify special tokens rejected by grammar
    CHECK(trie.isSpecial(0), "BOS is special");
    CHECK(trie.isSpecial(1), "EOS is special");
    CHECK(trie.isSpecial(2), "PAD is special");
    CHECK(trie.isSpecial(128821), "<think> is special");
    CHECK(trie.isSpecial(128822), "</think> is special");

    // ------------------------------------------------------------------
    // 1. EBNF / GBNF tests
    // ------------------------------------------------------------------
    {
        Grammar g;
        std::string err;
        bool ok = parseGbnf("root ::= \"answer=\" (\"yes\" | \"no\") \";level=\" [1-3]", g, err);
        CHECK(ok, ("parse DeepInfer EBNF: " + err).c_str());
        CHECK(matcherAcceptsString(g, trie, byteTok, "answer=yes;level=1"), "ebnf valid 1");
        CHECK(matcherAcceptsString(g, trie, byteTok, "answer=no;level=3"), "ebnf valid 2");
        CHECK(!matcherAcceptsString(g, trie, byteTok, "answer=maybe;level=1"), "ebnf reject invalid alt");
        CHECK(!matcherAcceptsString(g, trie, byteTok, "answer=yes;level=4"), "ebnf reject out-of-range digit");
        CHECK(!matcherAcceptsString(g, trie, byteTok, "answer=yes;level=1x"), "ebnf reject trailing char");
        CHECK(!matcherAcceptsString(g, trie, byteTok, "answer=yes"), "ebnf reject premature EOS");

        // Recursive balanced parens
        Grammar gp;
        CHECK(parseGbnf("root ::= \"(\" root \")\" | \"x\"", gp, err), "parse recursive GBNF");
        CHECK(matcherAcceptsString(gp, trie, byteTok, "x"), "rec depth 0");
        CHECK(matcherAcceptsString(gp, trie, byteTok, "(((x)))"), "rec depth 3");
        CHECK(!matcherAcceptsString(gp, trie, byteTok, "((x)"), "rec unbalanced");

        // Left-recursion guard (must not infinite-loop!)
        Grammar glr;
        CHECK(parseGbnf("root ::= root \"a\" | \"b\"", glr, err), "parse left-recursive GBNF");
        StructuredOutputMatcher mlr(glr, &trie, std::vector<int>(), -1);
        CHECK(mlr.isTokenAllowed(byteTok[(uint8_t)'b']), "left-rec still allows base 'b'");

        // Error handling
        Grammar bad;
        CHECK(!parseGbnf("root ::= missing_rule", bad, err), "reject undefined rule");
        CHECK(!parseGbnf("", bad, err), "reject empty grammar");
    }

    // ------------------------------------------------------------------
    // 2. Regex tests (ASCII + UTF-8 multi-byte split across byte tokens!)
    // ------------------------------------------------------------------
    {
        Grammar g;
        std::string err;
        CHECK(compileRegexToGrammar("[A-Z]{2}-[0-9]{3}", g, err), ("compile DeepInfer regex: " + err).c_str());
        CHECK(matcherAcceptsString(g, trie, byteTok, "AB-123"), "regex valid");
        CHECK(matcherAcceptsString(g, trie, byteTok, "ZZ-009"), "regex valid 2");
        CHECK(!matcherAcceptsString(g, trie, byteTok, "ab-123"), "regex reject lowercase");
        CHECK(!matcherAcceptsString(g, trie, byteTok, "AB-12"), "regex reject short");
        CHECK(!matcherAcceptsString(g, trie, byteTok, "AB-1234"), "regex reject long");

        Grammar g2;
        CHECK(compileRegexToGrammar("^(?:foo|bar)\\d{1,3}_\\w+\\.[A-Z]?$", g2, err), "compile complex regex");
        CHECK(matcherAcceptsString(g2, trie, byteTok, "foo42_ok_1.Z"), "complex regex valid 1");
        CHECK(matcherAcceptsString(g2, trie, byteTok, "bar7_a."), "complex regex valid 2");
        CHECK(!matcherAcceptsString(g2, trie, byteTok, "baz1_a.Z"), "complex regex reject");

        // UTF-8 multi-byte character split byte-by-byte!
        Grammar gu;
        CHECK(compileRegexToGrammar("\xE4\xB8\xAD\xE6\x96\x87-[0-9]{2}", gu, err), "compile UTF-8 regex");
        CHECK(matcherAcceptsString(gu, trie, byteTok, "\xE4\xB8\xAD\xE6\x96\x87-42"), "UTF-8 byte-by-byte match");
        CHECK(!matcherAcceptsString(gu, trie, byteTok, "\xE4\xB8\xAD-42"), "UTF-8 partial reject");
    }

    // ------------------------------------------------------------------
    // 3. JSON Object & JSON Schema tests
    // ------------------------------------------------------------------
    {
        Grammar gObj;
        CHECK(compileJsonObjectGrammar(gObj), "compile json_object");
        CHECK(matcherAcceptsString(gObj, trie, byteTok, "{\"a\": 1, \"b\": [true, false, null, \"hi\\n\\u0041\"], \"c\": -3.14e+2}"), "json_object valid nested");
        CHECK(matcherAcceptsString(gObj, trie, byteTok, "{}"), "json_object empty");
        CHECK(!matcherAcceptsString(gObj, trie, byteTok, "[1, 2]"), "json_object reject bare array");
        CHECK(!matcherAcceptsString(gObj, trie, byteTok, "{\"a\": 1,}"), "json_object reject trailing comma");

        // DeepInfer JSON Schema test
        nlohmann::json dsSchema = {
            {"type", "object"},
            {"properties", {
                {"color", {{"type", "string"}, {"enum", {"red", "green", "blue"}}}},
                {"count", {{"type", "integer"}, {"enum", {1, 2, 3}}}}
            }},
            {"required", {"color", "count"}},
            {"additionalProperties", false}
        };
        Grammar gDs;
        std::string err;
        CHECK(compileJsonSchemaToGrammar(dsSchema, gDs, err), ("compile DeepInfer JSON schema: " + err).c_str());
        CHECK(matcherAcceptsString(gDs, trie, byteTok, "{\"color\": \"red\", \"count\": 2}"), "DeepInfer schema valid");
        CHECK(!matcherAcceptsString(gDs, trie, byteTok, "{\"color\": \"purple\", \"count\": 2}"), "DeepInfer schema reject bad enum");
        CHECK(!matcherAcceptsString(gDs, trie, byteTok, "{\"color\": \"red\", \"count\": 5}"), "DeepInfer schema reject bad int enum");
        CHECK(!matcherAcceptsString(gDs, trie, byteTok, "{\"color\": \"red\", \"count\": 2, \"extra\": 1}"), "DeepInfer schema reject extra prop");

        // Complex schema: optional props, nullable union, pattern, format, minItems/maxItems, recursive $ref
        nlohmann::json complexSchema = {
            {"type", "object"},
            {"$defs", {
                {"node", {
                    {"type", "object"},
                    {"properties", {
                        {"id", {{"type", "string"}, {"pattern", "^[A-Z]{2}-[0-9]{2}$"}}},
                        {"next", {{"anyOf", {nlohmann::json({{"$ref", "#/$defs/node"}}), nlohmann::json({{"type", "null"}})}}}}
                    }},
                    {"required", {"id", "next"}},
                    {"additionalProperties", false}
                }}
            }},
            {"properties", {
                {"date", {{"type", "string"}, {"format", "date"}}},
                {"head", {{"$ref", "#/$defs/node"}}},
                {"note", {{"type", {"string", "null"}}}},
                {"tags", {{"type", "array"}, {"items", {{"type", "string"}}}, {"minItems", 1}, {"maxItems", 3}}}
            }},
            {"required", {"date", "head"}},
            {"additionalProperties", false}
        };
        Grammar gCx;
        CHECK(compileJsonSchemaToGrammar(complexSchema, gCx, err), ("compile complex recursive schema: " + err).c_str());
        CHECK(matcherAcceptsString(gCx, trie, byteTok,
            "{\"date\":\"2026-12-26\",\"head\":{\"id\":\"AA-01\",\"next\":{\"id\":\"BB-99\",\"next\":null}}}"),
            "complex schema valid without optionals");
        CHECK(matcherAcceptsString(gCx, trie, byteTok,
            "{\"date\":\"2026-12-26\",\"head\":{\"id\":\"AA-01\",\"next\":null},\"note\":\"hi\",\"tags\":[\"x\",\"y\"]}"),
            "complex schema valid with optionals");
        CHECK(!matcherAcceptsString(gCx, trie, byteTok,
            "{\"date\":\"2026-99-99\",\"head\":{\"id\":\"AA-01\",\"next\":null}}"),
            "complex schema reject bad date");
        CHECK(!matcherAcceptsString(gCx, trie, byteTok,
            "{\"date\":\"2026-12-26\",\"head\":{\"id\":\"bad\",\"next\":null}}"),
            "complex schema reject bad pattern");
        CHECK(!matcherAcceptsString(gCx, trie, byteTok,
            "{\"date\":\"2026-12-26\",\"head\":{\"id\":\"AA-01\",\"next\":null},\"tags\":[]}"),
            "complex schema reject empty tags (< minItems=1)");
    }

    // ------------------------------------------------------------------
    // 4. Trigger + Bound + Checkpoint/Rollback tests
    // ------------------------------------------------------------------
    {
        Grammar g;
        std::string err;
        CHECK(compileRegexToGrammar("OK-[0-9]", g, err), "compile trigger test regex");
        // Trigger sequence = [128822] (</think>)
        std::vector<int> trig;
        trig.push_back(128822);
        StructuredOutputMatcher m(g, &trie, trig, -1);

        CHECK(!m.isConstrained(), "unconstrained before </think>");
        CHECK(m.acceptToken(500), "free thinking token allowed");
        CHECK(m.acceptToken(128821), "free <think> allowed before trigger");
        CHECK(!m.isConstrained(), "still unconstrained before </think>");

        // Checkpoint right before </think>, simulate DSpark draft crossing </think>, then rollback!
        size_t ck = m.checkpoint();
        CHECK(m.acceptToken(128822), "accept </think> trigger");
        CHECK(m.isConstrained(), "constrained immediately after </think>");
        CHECK(!m.isTokenAllowed(500), "random prose token rejected after </think>");
        CHECK(m.isTokenAllowed(byteTok[(uint8_t)'O']), "'O' allowed after </think>");
        CHECK(m.acceptToken(byteTok[(uint8_t)'O']), "accept 'O'");
        CHECK(m.acceptToken(byteTok[(uint8_t)'K']), "accept 'K'");

        m.rollback(ck);
        CHECK(!m.isConstrained(), "rollback restored pre-</think> state");
        CHECK(m.acceptToken(128822), "re-accept </think>");
        CHECK(m.isConstrained(), "constrained again after re-accepting </think>");
        CHECK(m.acceptToken(byteTok[(uint8_t)'O']), "accept 'O'");
        CHECK(m.acceptToken(byteTok[(uint8_t)'K']), "accept 'K'");
        CHECK(m.acceptToken(byteTok[(uint8_t)'-']), "accept '-'");
        CHECK(m.acceptToken(byteTok[(uint8_t)'7']), "accept '7'");
        CHECK(m.isEosAllowed(), "EOS allowed at end");
        CHECK(m.acceptToken(1), "accept EOS");
        CHECK(m.isFinished(), "matcher finished after EOS");

        // Multi-token KMP trigger + bound_token_id
        std::vector<int> kmpTrig;
        kmpTrig.push_back(10);
        kmpTrig.push_back(10);
        kmpTrig.push_back(11);
        StructuredOutputMatcher mk(g, &trie, kmpTrig, 99);
        CHECK(mk.acceptToken(10), "kmp 1");
        CHECK(mk.acceptToken(10), "kmp 2");
        CHECK(mk.acceptToken(10), "kmp overlap");
        CHECK(!mk.isConstrained(), "still waiting for 11");
        CHECK(mk.acceptToken(99), "bound token fires");
        CHECK(mk.isConstrained(), "bound fired constrains to trigger");
        CHECK(!mk.isTokenAllowed(11), "bound resets kmp or forces remaining trigger");
        // Actually after 99 (which wasn't 11), KMP progress became 0, so forced trigger expects 10, 10, 11!
        CHECK(mk.isTokenAllowed(10), "forced trigger[0]=10");
        CHECK(mk.acceptToken(10), "accept forced 10");
        CHECK(mk.acceptToken(10), "accept forced 10");
        CHECK(mk.acceptToken(11), "accept forced 11");
        CHECK(mk.isTokenAllowed(byteTok[(uint8_t)'O']), "grammar active after forced trigger");
    }

    // ------------------------------------------------------------------
    // 5. Adversarial Distributed Top-K (8 nodes, K=64) Decoding + Speed Benchmark
    // ------------------------------------------------------------------
    {
        Sampler sampler((int)tokenizer.vocabSize, 1.0f, 0.95f, 12345ull);
        std::string err;

        // 5a. Regex [A-Z]{2}-[0-9]{3} (greedy & sampled, 8-node top-64)
        Grammar gRx;
        CHECK(compileRegexToGrammar("[A-Z]{2}-[0-9]{3}", gRx, err), "compile adv regex");
        double usRxG = 0.0, usRxS = 0.0;
        std::string rxG = runAdversarialDecode(gRx, trie, &tokenizer, &sampler, true, true, 32, usRxG);
        std::string rxS = runAdversarialDecode(gRx, trie, &tokenizer, &sampler, false, true, 32, usRxS);
        printf("Adversarial regex (8n top64): greedy='%s' (%.1f us/tok), sampled='%s' (%.1f us/tok)\n",
            rxG.c_str(), usRxG, rxS.c_str(), usRxS);
        CHECK(matcherAcceptsString(gRx, trie, byteTok, rxG), "adv regex greedy matches");
        CHECK(matcherAcceptsString(gRx, trie, byteTok, rxS), "adv regex sampled matches");

        // 5b. DeepInfer EBNF
        Grammar gEb;
        CHECK(parseGbnf("root ::= \"answer=\" (\"yes\" | \"no\") \";level=\" [1-3]", gEb, err), "compile adv ebnf");
        double usEb = 0.0;
        std::string ebOut = runAdversarialDecode(gEb, trie, &tokenizer, &sampler, false, true, 32, usEb);
        printf("Adversarial EBNF  (8n top64): sampled='%s' (%.1f us/tok)\n", ebOut.c_str(), usEb);
        CHECK(matcherAcceptsString(gEb, trie, byteTok, ebOut), "adv ebnf matches");

        // 5c. DeepInfer JSON Schema
        nlohmann::json dsSchema = {
            {"type", "object"},
            {"properties", {
                {"color", {{"type", "string"}, {"enum", {"red", "green", "blue"}}}},
                {"count", {{"type", "integer"}, {"enum", {1, 2, 3}}}}
            }},
            {"required", {"color", "count"}},
            {"additionalProperties", false}
        };
        Grammar gJs;
        CHECK(compileJsonSchemaToGrammar(dsSchema, gJs, err), "compile adv json schema");
        double usJsG = 0.0, usJsS = 0.0;
        std::string jsG = runAdversarialDecode(gJs, trie, &tokenizer, &sampler, true, true, 64, usJsG);
        std::string jsS = runAdversarialDecode(gJs, trie, &tokenizer, &sampler, false, true, 64, usJsS);
        printf("Adversarial JSON  (8n top64): greedy='%s' (%.1f us/tok), sampled='%s' (%.1f us/tok)\n",
            jsG.c_str(), usJsG, jsS.c_str(), usJsS);
        nlohmann::json parsedG = nlohmann::json::parse(jsG);
        nlohmann::json parsedS = nlohmann::json::parse(jsS);
        CHECK(parsedG.is_object() && parsedG.size() == 2u && parsedG.contains("color") && parsedG.contains("count"), "adv json greedy valid");
        CHECK(parsedS.is_object() && parsedS.size() == 2u && parsedS.contains("color") && parsedS.contains("count"), "adv json sampled valid");
    }

    // ------------------------------------------------------------------
    // 6. API request parsing tests (response_format, so_args, guided_*)
    // ------------------------------------------------------------------
    {
        nlohmann::json req1 = {
            {"messages", {nlohmann::json({{"role", "user"}, {"content", "hi"}})}},
            {"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "test"}, {"schema", {{"type", "object"}}}}}}}
        };
        InferenceParams p1 = parseInferenceParams(req1, 0.8f, 0.95f, 0ull);
        CHECK(p1.structured_output.type == SO_JSON_SCHEMA, "parse response_format json_schema");

        nlohmann::json req2 = {
            {"messages", {nlohmann::json({{"role", "user"}, {"content", "hi"}})}},
            {"so_args", {{"schema_type", "regex"}, {"schema", "[A-Z]{2}"}, {"trigger_token_ids", {128822}}, {"bound_token_id", 128821}}}
        };
        InferenceParams p2 = parseInferenceParams(req2, 0.8f, 0.95f, 0ull);
        CHECK(p2.structured_output.type == SO_REGEX && p2.structured_output.pattern == "[A-Z]{2}", "parse so_args regex");
        CHECK(p2.structured_output.hasExplicitTriggers && p2.structured_output.triggerTokenIds.size() == 1u && p2.structured_output.triggerTokenIds[0] == 128822, "parse so_args trigger_token_ids");
        CHECK(p2.structured_output.boundTokenId == 128821, "parse so_args bound_token_id");

        nlohmann::json req3 = {
            {"messages", {nlohmann::json({{"role", "user"}, {"content", "hi"}})}},
            {"response_format", {{"type", "json_object"}}}
        };
        InferenceParams p3 = parseInferenceParams(req3, 0.8f, 0.95f, 0ull);
        CHECK(p3.structured_output.type == SO_JSON_OBJECT, "parse response_format json_object");
    }

    printf("\n=== structured-output-test: %d passed, %d failed ===\n", gPassed, gFailed);
    return gFailed == 0 ? 0 : 1;
}
