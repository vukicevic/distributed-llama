#ifndef STRUCTURED_OUTPUT_HPP
#define STRUCTURED_OUTPUT_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "json.hpp"
#include "tokenizer.hpp"

enum StructuredOutputType {
    SO_NONE = 0,
    SO_JSON_OBJECT = 1,
    SO_JSON_SCHEMA = 2,
    SO_REGEX = 3,
    SO_EBNF = 4
};

struct StructuredOutputSpec {
    StructuredOutputType type;
    std::string pattern;       // SO_REGEX or SO_EBNF source
    nlohmann::json jsonSchema; // SO_JSON_SCHEMA object
    bool hasExplicitTriggers;  // true if trigger_token_ids was explicitly set in request
    std::vector<int> triggerTokenIds;
    int boundTokenId;          // -1 if none

    StructuredOutputSpec()
        : type(SO_NONE),
          pattern(),
          jsonSchema(),
          hasExplicitTriggers(false),
          triggerTokenIds(),
          boundTokenId(-1) {}

    bool enabled() const { return type != SO_NONE; }
};

enum GrammarElemType {
    GE_END = 0,
    GE_ALT = 1,
    GE_RULE_REF = 2,
    GE_CHAR = 3,
    GE_CHAR_NOT = 4,
    GE_CHAR_RNG_UPPER = 5,
    GE_CHAR_ALT = 6,
    GE_CHAR_ANY = 7
};

struct GrammarElement {
    GrammarElemType type;
    uint32_t value;
};

struct Grammar {
    std::vector<std::vector<GrammarElement>> rules;
    uint32_t rootRule;

    Grammar() : rules(), rootRule(0u) {}
    bool empty() const { return rules.empty(); }
};

// Compilers
bool parseGbnf(const std::string &src, Grammar &out, std::string &err);
bool compileRegexToGrammar(const std::string &pattern, Grammar &out, std::string &err);
bool compileJsonObjectGrammar(Grammar &out);
bool compileJsonSchemaToGrammar(const nlohmann::json &schema, Grammar &out, std::string &err);
bool compileStructuredOutput(const StructuredOutputSpec &spec, Grammar &out, std::string &err);

// Pre-built flat byte-trie over all regular (non-special) vocabulary tokens
class VocabTrie {
public:
    struct Edge {
        uint8_t byte;
        uint32_t child;
    };
    struct Node {
        uint32_t edgeStart;
        uint16_t edgeCount;
        uint32_t tokStart;
        uint16_t tokCount;
    };

    VocabTrie();
    void build(const Tokenizer *tokenizer);

    unsigned int vocabSize() const { return vocabSz; }
    bool isSpecial(int tokenId) const {
        return tokenId < 0 || (unsigned int)tokenId >= vocabSz || specialFlags[(size_t)tokenId] != 0u;
    }
    bool isEos(int tokenId) const {
        for (size_t i = 0; i < eosIds.size(); i++) {
            if (eosIds[i] == tokenId) return true;
        }
        return false;
    }
    int primaryEos() const { return eosIds.empty() ? -1 : eosIds[0]; }
    const std::vector<int> &getEosIds() const { return eosIds; }

    const char *tokenBytes(int tokenId, unsigned int &outLen) const {
        if (tokenId < 0 || (unsigned int)tokenId >= vocabSz) {
            outLen = 0u;
            return nullptr;
        }
        outLen = tokLens[(size_t)tokenId];
        return tokPtrs[(size_t)tokenId];
    }

    const std::vector<Node> &getNodes() const { return nodes; }
    const std::vector<Edge> &getEdges() const { return edges; }
    const std::vector<int> &getTrieTokens() const { return trieTokens; }

private:
    unsigned int vocabSz;
    std::vector<const char *> tokPtrs;
    std::vector<unsigned int> tokLens;
    std::vector<uint8_t> specialFlags;
    std::vector<int> eosIds;
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<int> trieTokens;
};

struct GrammarRulePos {
    uint32_t rule;
    uint32_t pos;

    bool operator==(const GrammarRulePos &o) const { return rule == o.rule && pos == o.pos; }
    bool operator<(const GrammarRulePos &o) const {
        return (rule != o.rule) ? (rule < o.rule) : (pos < o.pos);
    }
};

struct GrammarState {
    std::vector<std::vector<GrammarRulePos>> stacks;
    uint8_t utf8Buf[4];
    uint8_t utf8Len;
    uint8_t utf8Need;

    GrammarState() : stacks(), utf8Len(0u), utf8Need(0u) {
        utf8Buf[0] = utf8Buf[1] = utf8Buf[2] = utf8Buf[3] = 0u;
    }

    bool isEosAllowed() const;
    bool hasNonEmptyStack() const;
    bool advanceByte(const Grammar &g, uint8_t b, GrammarState &out) const;
    void computeAllowedBytes(const Grammar &g, uint64_t mask[4]) const;
};

// Stateful matcher with KMP trigger/bound support, O(1) checkpoint/rollback for DSpark,
// and fast top-K-first + byte-trie-fallback constrained sampling.
class StructuredOutputMatcher {
public:
    StructuredOutputMatcher(
        const Grammar &grammar,
        const VocabTrie *vocabTrie,
        const std::vector<int> &triggerTokenIds,
        int boundTokenId = -1);

    bool isConstrained() const;
    bool isFinished() const;
    bool isEosAllowed() const;
    bool isTokenAllowed(int tokenId) const;
    bool acceptToken(int tokenId);

    size_t checkpoint() const { return history.size(); }
    void rollback(size_t ckpt);

    // Collect all grammar-allowed token IDs (via byte-trie DFS + EOS check)
    void collectAllowedTokens(std::vector<int> &outTokens) const;

    // Exact constrained top-K probability distribution (sums to 1.0 over valid tokens, <= maxOut).
    // Works with full logits (topKLogits == 0), distributed top-K logits (topKLogits > 0),
    // and compact argmax logits.
    unsigned int getConstrainedProbs(
        const float *logits,
        unsigned int nNodes,
        unsigned int topKLogits,
        bool compactLogits,
        const Sampler *sampler,
        bool greedy,
        int *outTokens,
        float *outProbs,
        unsigned int maxOut) const;

    // Sample one grammar-valid token (handles greedy, temp, top-p, distributed top-K, full logits)
    int sampleToken(
        const float *logits,
        unsigned int nNodes,
        unsigned int topKLogits,
        bool compactLogits,
        Sampler *sampler,
        bool greedy) const;

private:
    struct Snapshot {
        GrammarState state;
        size_t triggerProgress;
        int tokensAfterBound;
        int tokensAfterEos;
    };

    Grammar grammar;
    const VocabTrie *trie;
    std::vector<int> triggerTokens;
    std::vector<size_t> triggerFailure;
    int boundTokenId;

    GrammarState curState;
    size_t triggerProgress;
    int tokensAfterBound;
    int tokensAfterEos;
    std::vector<Snapshot> history;

    bool triggerPending() const { return triggerProgress < triggerTokens.size(); }
    bool boundFired() const { return tokensAfterBound >= 0; }
    bool advanceTokenState(int tokenId, GrammarState &outState) const;
    void dfsTrie(uint32_t nodeIdx, const GrammarState &st, std::vector<int> &outTokens) const;
};

#endif
