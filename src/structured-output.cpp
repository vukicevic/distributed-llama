#include "structured-output.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace {

static const size_t SO_MAX_STACKS = 512u;
static const size_t SO_MAX_STACK_DEPTH = 64u;
static const uint32_t SO_MAX_CODEPOINT = 0x10FFFFu;
static const int SO_MAX_REPEAT = 256;

// ---------------------------------------------------------------------------
// UTF-8 decoding helpers
// ---------------------------------------------------------------------------

static bool decodeUtf8At(const std::string &s, size_t &pos, uint32_t &outCp) {
    if (pos >= s.size()) return false;
    const uint8_t c0 = (uint8_t)s[pos];
    if (c0 < 0x80u) {
        outCp = c0;
        pos += 1u;
        return true;
    }
    if ((c0 & 0xE0u) == 0xC0u) {
        if (pos + 1u >= s.size()) return false;
        const uint8_t c1 = (uint8_t)s[pos + 1u];
        if ((c1 & 0xC0u) != 0x80u) return false;
        uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
        if (cp < 0x80u) return false;
        outCp = cp;
        pos += 2u;
        return true;
    }
    if ((c0 & 0xF0u) == 0xE0u) {
        if (pos + 2u >= s.size()) return false;
        const uint8_t c1 = (uint8_t)s[pos + 1u];
        const uint8_t c2 = (uint8_t)s[pos + 2u];
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
        uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)(c1 & 0x3Fu) << 6) | (uint32_t)(c2 & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        outCp = cp;
        pos += 3u;
        return true;
    }
    if ((c0 & 0xF8u) == 0xF0u) {
        if (pos + 3u >= s.size()) return false;
        const uint8_t c1 = (uint8_t)s[pos + 1u];
        const uint8_t c2 = (uint8_t)s[pos + 2u];
        const uint8_t c3 = (uint8_t)s[pos + 3u];
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
        uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(c1 & 0x3Fu) << 12) |
                      ((uint32_t)(c2 & 0x3Fu) << 6) | (uint32_t)(c3 & 0x3Fu);
        if (cp < 0x10000u || cp > SO_MAX_CODEPOINT) return false;
        outCp = cp;
        pos += 4u;
        return true;
    }
    return false;
}

static bool hexVal(char c, uint32_t &v) {
    if (c >= '0' && c <= '9') { v = (uint32_t)(c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { v = (uint32_t)(10 + (c - 'a')); return true; }
    if (c >= 'A' && c <= 'F') { v = (uint32_t)(10 + (c - 'A')); return true; }
    return false;
}

static bool parseHexDigits(const std::string &s, size_t &pos, int count, uint32_t &out) {
    if (pos + (size_t)count > s.size()) return false;
    uint32_t val = 0u;
    for (int i = 0; i < count; i++) {
        uint32_t d = 0u;
        if (!hexVal(s[pos + (size_t)i], d)) return false;
        val = (val << 4) | d;
    }
    pos += (size_t)count;
    out = val;
    return true;
}

static std::string gbnfEscapeLiteral(const std::string &raw) {
    std::string out;
    out.push_back('"');
    for (size_t i = 0; i < raw.size(); i++) {
        const unsigned char c = (unsigned char)raw[i];
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02X", (unsigned int)c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    out.push_back('"');
    return out;
}

// ---------------------------------------------------------------------------
// Grammar Builder helper for GBNF / Regex / JSON Schema
// ---------------------------------------------------------------------------

struct GrammarBuilder {
    std::map<std::string, uint32_t> nameToId;
    std::vector<std::vector<GrammarElement>> rules;
    uint32_t anonCounter;

    GrammarBuilder() : nameToId(), rules(), anonCounter(0u) {}

    uint32_t getOrCreateRule(const std::string &name) {
        std::map<std::string, uint32_t>::iterator it = nameToId.find(name);
        if (it != nameToId.end()) return it->second;
        uint32_t id = (uint32_t)rules.size();
        nameToId[name] = id;
        rules.push_back(std::vector<GrammarElement>());
        return id;
    }

    uint32_t createAnonRule(const std::string &prefix) {
        std::ostringstream oss;
        oss << "__" << prefix << "_" << (anonCounter++);
        return getOrCreateRule(oss.str());
    }

    static void appendRule(std::vector<GrammarElement> &dst, const std::vector<GrammarElement> &src) {
        dst.insert(dst.end(), src.begin(), src.end());
    }

    static std::vector<GrammarElement> makeCharRanges(
        const std::vector<std::pair<uint32_t, uint32_t>> &ranges,
        bool negated) {
        std::vector<GrammarElement> out;
        if (ranges.empty()) return out;
        for (size_t i = 0; i < ranges.size(); i++) {
            uint32_t lo = ranges[i].first;
            uint32_t hi = ranges[i].second;
            if (lo > hi) std::swap(lo, hi);
            GrammarElement first;
            first.type = (i == 0u) ? (negated ? GE_CHAR_NOT : GE_CHAR) : GE_CHAR_ALT;
            first.value = lo;
            out.push_back(first);
            if (hi > lo) {
                GrammarElement upper;
                upper.type = GE_CHAR_RNG_UPPER;
                upper.value = hi;
                out.push_back(upper);
            }
        }
        return out;
    }

    uint32_t wrapQuantifier(const std::vector<GrammarElement> &atom, int minRep, int maxRep) {
        // Right-recursive encoding (avoids left recursion!)
        // minRep >= 0, maxRep == -1 means unbounded
        if (minRep == 0 && maxRep == 0) {
            uint32_t r = createAnonRule("empty");
            GrammarElement endE = {GE_END, 0u};
            rules[r].push_back(endE);
            return r;
        }
        if (minRep == 0 && maxRep == -1) {
            // r ::= atom r | ""
            uint32_t r = createAnonRule("star");
            std::vector<GrammarElement> body;
            appendRule(body, atom);
            GrammarElement ref = {GE_RULE_REF, r};
            body.push_back(ref);
            GrammarElement alt = {GE_ALT, 0u};
            body.push_back(alt);
            GrammarElement endE = {GE_END, 0u};
            body.push_back(endE);
            rules[r] = body;
            return r;
        }
        if (minRep == 1 && maxRep == -1) {
            // r ::= atom r | atom
            uint32_t r = createAnonRule("plus");
            std::vector<GrammarElement> body;
            appendRule(body, atom);
            GrammarElement ref = {GE_RULE_REF, r};
            body.push_back(ref);
            GrammarElement alt = {GE_ALT, 0u};
            body.push_back(alt);
            appendRule(body, atom);
            GrammarElement endE = {GE_END, 0u};
            body.push_back(endE);
            rules[r] = body;
            return r;
        }
        if (minRep == 0 && maxRep == 1) {
            // r ::= atom | ""
            uint32_t r = createAnonRule("opt");
            std::vector<GrammarElement> body;
            appendRule(body, atom);
            GrammarElement alt = {GE_ALT, 0u};
            body.push_back(alt);
            GrammarElement endE = {GE_END, 0u};
            body.push_back(endE);
            rules[r] = body;
            return r;
        }
        // General {minRep, maxRep}
        std::vector<GrammarElement> unit = atom;
        if (atom.size() > 2u) {
            uint32_t ar = createAnonRule("atom");
            rules[ar] = atom;
            GrammarElement endE = {GE_END, 0u};
            rules[ar].push_back(endE);
            unit.clear();
            GrammarElement ref = {GE_RULE_REF, ar};
            unit.push_back(ref);
        }
        uint32_t r = createAnonRule("rep");
        std::vector<GrammarElement> body;
        for (int i = 0; i < minRep; i++)
            appendRule(body, unit);
        if (maxRep < 0) {
            uint32_t star = wrapQuantifier(unit, 0, -1);
            GrammarElement ref = {GE_RULE_REF, star};
            body.push_back(ref);
        } else if (maxRep > minRep) {
            int optCount = maxRep - minRep;
            uint32_t tailRule = 0u;
            bool hasTail = false;
            for (int k = 0; k < optCount; k++) {
                uint32_t cur = createAnonRule("reopt");
                std::vector<GrammarElement> ob;
                appendRule(ob, unit);
                if (hasTail) {
                    GrammarElement ref = {GE_RULE_REF, tailRule};
                    ob.push_back(ref);
                }
                GrammarElement alt = {GE_ALT, 0u};
                ob.push_back(alt);
                GrammarElement endE = {GE_END, 0u};
                ob.push_back(endE);
                rules[cur] = ob;
                tailRule = cur;
                hasTail = true;
            }
            if (hasTail) {
                GrammarElement ref = {GE_RULE_REF, tailRule};
                body.push_back(ref);
            }
        }
        GrammarElement endE = {GE_END, 0u};
        body.push_back(endE);
        rules[r] = body;
        return r;
    }
};

// ---------------------------------------------------------------------------
// GBNF / EBNF Parser
// ---------------------------------------------------------------------------

class GbnfParser {
public:
    const std::string &src;
    size_t pos;
    GrammarBuilder &gb;
    std::string err;

    GbnfParser(const std::string &s, GrammarBuilder &b) : src(s), pos(0u), gb(b), err() {}

    void skipWs(bool allowNewline) {
        while (pos < src.size()) {
            char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || (allowNewline && c == '\n')) {
                pos++;
            } else if (c == '#') {
                while (pos < src.size() && src[pos] != '\n') pos++;
            } else {
                break;
            }
        }
    }

    static bool isIdentStart(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    }

    static bool isIdentChar(char c) {
        return isIdentStart(c) || (c >= '0' && c <= '9') || c == '-';
    }

    bool parseIdent(std::string &out) {
        if (pos >= src.size() || !isIdentStart(src[pos])) return false;
        size_t start = pos;
        pos++;
        while (pos < src.size() && isIdentChar(src[pos])) pos++;
        out = src.substr(start, pos - start);
        return true;
    }

    bool parseEscape(uint32_t &outCp) {
        if (pos >= src.size()) { err = "Unexpected EOF in escape sequence"; return false; }
        char c = src[pos++];
        switch (c) {
            case 'n': outCp = '\n'; return true;
            case 'r': outCp = '\r'; return true;
            case 't': outCp = '\t'; return true;
            case 'f': outCp = '\f'; return true;
            case 'v': outCp = '\v'; return true;
            case '"': outCp = '"'; return true;
            case '\'': outCp = '\''; return true;
            case '\\': outCp = '\\'; return true;
            case ']': outCp = ']'; return true;
            case '-': outCp = '-'; return true;
            case 'x':
                if (!parseHexDigits(src, pos, 2, outCp)) { err = "Invalid \\xHH escape"; return false; }
                return true;
            case 'u':
                if (!parseHexDigits(src, pos, 4, outCp)) { err = "Invalid \\uHHHH escape"; return false; }
                return true;
            case 'U':
                if (!parseHexDigits(src, pos, 8, outCp) || outCp > SO_MAX_CODEPOINT) { err = "Invalid \\UHHHHHHHH escape"; return false; }
                return true;
            default:
                outCp = (uint8_t)c;
                return true;
        }
    }

    bool parseCharClass(std::vector<GrammarElement> &out) {
        pos++;
        bool negated = false;
        if (pos < src.size() && src[pos] == '^') {
            negated = true;
            pos++;
        }
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
        bool first = true;
        while (pos < src.size()) {
            if (src[pos] == ']' && !first) {
                pos++;
                if (ranges.empty()) { err = "Empty character class []"; return false; }
                out = GrammarBuilder::makeCharRanges(ranges, negated);
                return true;
            }
            first = false;
            uint32_t cp1 = 0u;
            if (src[pos] == '\\') {
                pos++;
                if (!parseEscape(cp1)) return false;
            } else {
                if (!decodeUtf8At(src, pos, cp1)) { err = "Invalid UTF-8 in char class"; return false; }
            }
            if (pos + 1u < src.size() && src[pos] == '-' && src[pos + 1u] != ']') {
                pos++;
                uint32_t cp2 = 0u;
                if (src[pos] == '\\') {
                    pos++;
                    if (!parseEscape(cp2)) return false;
                } else {
                    if (!decodeUtf8At(src, pos, cp2)) { err = "Invalid UTF-8 in char range"; return false; }
                }
                ranges.push_back(std::make_pair(cp1, cp2));
            } else {
                ranges.push_back(std::make_pair(cp1, cp1));
            }
        }
        err = "Unterminated character class [...]";
        return false;
    }

    bool parseStringLiteral(std::vector<GrammarElement> &out) {
        char quote = src[pos++];
        while (pos < src.size()) {
            if (src[pos] == quote) {
                pos++;
                return true;
            }
            uint32_t cp = 0u;
            if (src[pos] == '\\') {
                pos++;
                if (!parseEscape(cp)) return false;
            } else {
                if (!decodeUtf8At(src, pos, cp)) { err = "Invalid UTF-8 in string literal"; return false; }
            }
            GrammarElement el = {GE_CHAR, cp};
            out.push_back(el);
        }
        err = "Unterminated string literal";
        return false;
    }

    bool parseQuantifier(int &minRep, int &maxRep) {
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '*') { pos++; minRep = 0; maxRep = -1; return true; }
        if (c == '+') { pos++; minRep = 1; maxRep = -1; return true; }
        if (c == '?') { pos++; minRep = 0; maxRep = 1; return true; }
        if (c == '{') {
            size_t save = pos++;
            auto readInt = [&](int &val) -> bool {
                if (pos >= src.size() || !std::isdigit((unsigned char)src[pos])) return false;
                long v = 0;
                while (pos < src.size() && std::isdigit((unsigned char)src[pos])) {
                    v = v * 10 + (src[pos] - '0');
                    if (v > SO_MAX_REPEAT) v = SO_MAX_REPEAT;
                    pos++;
                }
                val = (int)v;
                return true;
            };
            int lo = 0, hi = -1;
            bool hasLo = readInt(lo);
            if (pos < src.size() && src[pos] == '}') {
                if (!hasLo) { pos = save; return false; }
                pos++;
                minRep = lo;
                maxRep = lo;
                return true;
            }
            if (pos < src.size() && src[pos] == ',') {
                pos++;
                bool hasHi = readInt(hi);
                if (pos < src.size() && src[pos] == '}') {
                    if (!hasLo && !hasHi) { pos = save; return false; }
                    pos++;
                    minRep = hasLo ? lo : 0;
                    maxRep = hasHi ? hi : -1;
                    if (maxRep >= 0 && maxRep < minRep) { err = "Invalid repetition range {m,n} with n < m"; return false; }
                    return true;
                }
            }
            pos = save;
            return false;
        }
        return false;
    }

    bool parseAlternates(std::vector<GrammarElement> &out, bool inParens) {
        if (!parseSequence(out, inParens)) return false;
        while (true) {
            skipWs(inParens);
            if (pos < src.size() && src[pos] == '|') {
                pos++;
                skipWs(true);
                GrammarElement alt = {GE_ALT, 0u};
                out.push_back(alt);
                if (!parseSequence(out, inParens)) return false;
            } else {
                break;
            }
        }
        return true;
    }

    bool parseSequence(std::vector<GrammarElement> &out, bool inParens) {
        while (true) {
            skipWs(inParens);
            if (pos >= src.size()) break;
            char c = src[pos];
            if (c == '|' || c == ')' || (!inParens && c == '\n')) break;

            if (!inParens && isIdentStart(c)) {
                size_t look = pos;
                while (look < src.size() && isIdentChar(src[look])) look++;
                while (look < src.size() && (src[look] == ' ' || src[look] == '\t')) look++;
                if (look + 2u < src.size() && src[look] == ':' && src[look + 1u] == ':' && src[look + 2u] == '=') {
                    break;
                }
            }

            std::vector<GrammarElement> atom;
            if (c == '"' || c == '\'') {
                if (!parseStringLiteral(atom)) return false;
            } else if (c == '[') {
                if (!parseCharClass(atom)) return false;
            } else if (c == '.') {
                pos++;
                GrammarElement anyE = {GE_CHAR_ANY, 0u};
                atom.push_back(anyE);
            } else if (c == '(') {
                pos++;
                std::vector<GrammarElement> sub;
                if (!parseAlternates(sub, true)) return false;
                skipWs(true);
                if (pos >= src.size() || src[pos] != ')') { err = "Expected closing ')'"; return false; }
                pos++;
                bool hasAlt = false;
                for (size_t i = 0; i < sub.size(); i++) {
                    if (sub[i].type == GE_ALT) { hasAlt = true; break; }
                }
                if (hasAlt) {
                    uint32_t gr = gb.createAnonRule("grp");
                    gb.rules[gr] = sub;
                    GrammarElement endE = {GE_END, 0u};
                    gb.rules[gr].push_back(endE);
                    GrammarElement ref = {GE_RULE_REF, gr};
                    atom.push_back(ref);
                } else {
                    atom = sub;
                }
            } else if (isIdentStart(c)) {
                std::string name;
                parseIdent(name);
                uint32_t rid = gb.getOrCreateRule(name);
                GrammarElement ref = {GE_RULE_REF, rid};
                atom.push_back(ref);
            } else {
                err = std::string("Unexpected character in GBNF: '") + c + "'";
                return false;
            }

            int minRep = 1, maxRep = 1;
            if (parseQuantifier(minRep, maxRep)) {
                if (!err.empty()) return false;
                uint32_t qr = gb.wrapQuantifier(atom, minRep, maxRep);
                GrammarElement ref = {GE_RULE_REF, qr};
                out.push_back(ref);
            } else {
                GrammarBuilder::appendRule(out, atom);
            }
        }
        return true;
    }

    bool parseAll(uint32_t &outRootRule) {
        bool hasFirst = false;
        uint32_t firstRule = 0u;
        std::set<uint32_t> definedRules;
        while (true) {
            skipWs(true);
            if (pos >= src.size()) break;
            std::string ruleName;
            if (!parseIdent(ruleName)) {
                err = "Expected rule name in GBNF";
                return false;
            }
            skipWs(false);
            if (pos + 2u >= src.size() || src[pos] != ':' || src[pos + 1u] != ':' || src[pos + 2u] != '=') {
                err = "Expected '::=' after rule name '" + ruleName + "'";
                return false;
            }
            pos += 3u;
            skipWs(false);
            uint32_t rid = gb.getOrCreateRule(ruleName);
            if (!hasFirst) { firstRule = rid; hasFirst = true; }
            std::vector<GrammarElement> body;
            if (!parseAlternates(body, false)) return false;
            GrammarElement endE = {GE_END, 0u};
            body.push_back(endE);
            gb.rules[rid] = body;
            definedRules.insert(rid);
        }
        if (!hasFirst) {
            err = "Empty grammar";
            return false;
        }
        for (std::map<std::string, uint32_t>::const_iterator it = gb.nameToId.begin(); it != gb.nameToId.end(); ++it) {
            if (it->first.size() >= 2u && it->first[0] == '_' && it->first[1] == '_') continue;
            if (definedRules.find(it->second) == definedRules.end()) {
                err = "Undefined rule referenced in GBNF: '" + it->first + "'";
                return false;
            }
        }
        std::map<std::string, uint32_t>::const_iterator rootIt = gb.nameToId.find("root");
        outRootRule = (rootIt != gb.nameToId.end()) ? rootIt->second : firstRule;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Regex Parser -> Grammar IR
// ---------------------------------------------------------------------------

class RegexCompiler {
public:
    const std::string &pat;
    size_t pos;
    GrammarBuilder &gb;
    bool jsonStringMode;
    std::string err;

    RegexCompiler(const std::string &p, GrammarBuilder &b, bool jsonStr)
        : pat(p), pos(0u), gb(b), jsonStringMode(jsonStr), err() {}

    static void addShorthandRanges(char code, std::vector<std::pair<uint32_t, uint32_t>> &ranges, bool &isNeg) {
        isNeg = false;
        switch (code) {
            case 'd':
                ranges.push_back(std::make_pair('0', '9'));
                break;
            case 'D':
                isNeg = true;
                ranges.push_back(std::make_pair('0', '9'));
                break;
            case 'w':
                ranges.push_back(std::make_pair('0', '9'));
                ranges.push_back(std::make_pair('A', 'Z'));
                ranges.push_back(std::make_pair('a', 'z'));
                ranges.push_back(std::make_pair('_', '_'));
                break;
            case 'W':
                isNeg = true;
                ranges.push_back(std::make_pair('0', '9'));
                ranges.push_back(std::make_pair('A', 'Z'));
                ranges.push_back(std::make_pair('a', 'z'));
                ranges.push_back(std::make_pair('_', '_'));
                break;
            case 's':
                ranges.push_back(std::make_pair(' ', ' '));
                ranges.push_back(std::make_pair('\t', '\t'));
                ranges.push_back(std::make_pair('\n', '\n'));
                ranges.push_back(std::make_pair('\r', '\r'));
                ranges.push_back(std::make_pair('\f', '\f'));
                ranges.push_back(std::make_pair('\v', '\v'));
                break;
            case 'S':
                isNeg = true;
                ranges.push_back(std::make_pair(' ', ' '));
                ranges.push_back(std::make_pair('\t', '\t'));
                ranges.push_back(std::make_pair('\n', '\n'));
                ranges.push_back(std::make_pair('\r', '\r'));
                ranges.push_back(std::make_pair('\f', '\f'));
                ranges.push_back(std::make_pair('\v', '\v'));
                break;
            default:
                break;
        }
    }

    static std::vector<std::pair<uint32_t, uint32_t>> complementRanges(
        const std::vector<std::pair<uint32_t, uint32_t>> &in,
        uint32_t maxCp) {
        std::vector<std::pair<uint32_t, uint32_t>> sorted = in;
        std::sort(sorted.begin(), sorted.end());
        std::vector<std::pair<uint32_t, uint32_t>> merged;
        for (size_t i = 0; i < sorted.size(); i++) {
            uint32_t lo = sorted[i].first, hi = sorted[i].second;
            if (lo > hi) std::swap(lo, hi);
            if (!merged.empty() && lo <= merged.back().second + 1u) {
                if (hi > merged.back().second) merged.back().second = hi;
            } else {
                merged.push_back(std::make_pair(lo, hi));
            }
        }
        std::vector<std::pair<uint32_t, uint32_t>> out;
        uint32_t cur = 0u;
        for (size_t i = 0; i < merged.size(); i++) {
            if (merged[i].first > cur)
                out.push_back(std::make_pair(cur, merged[i].first - 1u));
            if (merged[i].second >= maxCp) return out;
            cur = merged[i].second + 1u;
        }
        if (cur <= maxCp) out.push_back(std::make_pair(cur, maxCp));
        return out;
    }

    std::vector<GrammarElement> buildCharClass(
        const std::vector<std::pair<uint32_t, uint32_t>> &rawRanges,
        bool negated) const {
        if (!jsonStringMode) {
            return GrammarBuilder::makeCharRanges(rawRanges, negated);
        }
        if (negated) {
            std::vector<std::pair<uint32_t, uint32_t>> r = rawRanges;
            r.push_back(std::make_pair(0x00u, 0x1Fu));
            r.push_back(std::make_pair((uint32_t)'"', (uint32_t)'"'));
            r.push_back(std::make_pair((uint32_t)'\\', (uint32_t)'\\'));
            return GrammarBuilder::makeCharRanges(r, true);
        }
        std::vector<std::pair<uint32_t, uint32_t>> filtered;
        for (size_t i = 0; i < rawRanges.size(); i++) {
            uint32_t lo = rawRanges[i].first, hi = rawRanges[i].second;
            if (lo > hi) std::swap(lo, hi);
            if (hi < 0x20u) continue;
            if (lo < 0x20u) lo = 0x20u;
            uint32_t forb[2] = {0x22u, 0x5Cu};
            uint32_t cur = lo;
            for (int f = 0; f < 2; f++) {
                if (forb[f] >= cur && forb[f] <= hi) {
                    if (forb[f] > cur) filtered.push_back(std::make_pair(cur, forb[f] - 1u));
                    cur = forb[f] + 1u;
                }
            }
            if (cur <= hi) filtered.push_back(std::make_pair(cur, hi));
        }
        return GrammarBuilder::makeCharRanges(filtered, false);
    }

    bool parseRegexCharEscape(uint32_t &outCp) {
        if (pos >= pat.size()) { err = "Trailing backslash in regex"; return false; }
        char c = pat[pos++];
        switch (c) {
            case 'n': outCp = '\n'; return true;
            case 'r': outCp = '\r'; return true;
            case 't': outCp = '\t'; return true;
            case 'f': outCp = '\f'; return true;
            case 'v': outCp = '\v'; return true;
            case 'x':
                if (!parseHexDigits(pat, pos, 2, outCp)) { err = "Invalid \\xHH in regex"; return false; }
                return true;
            case 'u':
                if (!parseHexDigits(pat, pos, 4, outCp)) { err = "Invalid \\uHHHH in regex"; return false; }
                return true;
            default:
                outCp = (uint8_t)c;
                return true;
        }
    }

    bool parseBracket(std::vector<GrammarElement> &out) {
        pos++;
        bool negated = false;
        if (pos < pat.size() && pat[pos] == '^') {
            negated = true;
            pos++;
        }
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
        bool first = true;
        while (pos < pat.size()) {
            if (pat[pos] == ']' && !first) {
                pos++;
                if (ranges.empty()) { err = "Empty regex character class []"; return false; }
                out = buildCharClass(ranges, negated);
                if (out.empty()) { err = "Character class has no valid JSON characters"; return false; }
                return true;
            }
            first = false;
            if (pat[pos] == '\\' && pos + 1u < pat.size() &&
                (pat[pos + 1u] == 'd' || pat[pos + 1u] == 'D' ||
                 pat[pos + 1u] == 'w' || pat[pos + 1u] == 'W' ||
                 pat[pos + 1u] == 's' || pat[pos + 1u] == 'S')) {
                char code = pat[pos + 1u];
                pos += 2u;
                std::vector<std::pair<uint32_t, uint32_t>> sh;
                bool shNeg = false;
                addShorthandRanges(code, sh, shNeg);
                if (shNeg) sh = complementRanges(sh, SO_MAX_CODEPOINT);
                ranges.insert(ranges.end(), sh.begin(), sh.end());
                continue;
            }
            uint32_t cp1 = 0u;
            if (pat[pos] == '\\') {
                pos++;
                if (!parseRegexCharEscape(cp1)) return false;
            } else {
                if (!decodeUtf8At(pat, pos, cp1)) { err = "Invalid UTF-8 in regex bracket"; return false; }
            }
            if (pos + 1u < pat.size() && pat[pos] == '-' && pat[pos + 1u] != ']') {
                pos++;
                uint32_t cp2 = 0u;
                if (pat[pos] == '\\') {
                    pos++;
                    if (!parseRegexCharEscape(cp2)) return false;
                } else {
                    if (!decodeUtf8At(pat, pos, cp2)) { err = "Invalid UTF-8 in regex range"; return false; }
                }
                ranges.push_back(std::make_pair(cp1, cp2));
            } else {
                ranges.push_back(std::make_pair(cp1, cp1));
            }
        }
        err = "Unterminated regex character class [...]";
        return false;
    }

    bool parseQuantifier(int &minRep, int &maxRep) {
        if (pos >= pat.size()) return false;
        char c = pat[pos];
        bool found = false;
        if (c == '*') { pos++; minRep = 0; maxRep = -1; found = true; }
        else if (c == '+') { pos++; minRep = 1; maxRep = -1; found = true; }
        else if (c == '?') { pos++; minRep = 0; maxRep = 1; found = true; }
        else if (c == '{') {
            size_t save = pos++;
            auto readInt = [&](int &val) -> bool {
                if (pos >= pat.size() || !std::isdigit((unsigned char)pat[pos])) return false;
                long v = 0;
                while (pos < pat.size() && std::isdigit((unsigned char)pat[pos])) {
                    v = v * 10 + (pat[pos] - '0');
                    if (v > SO_MAX_REPEAT) v = SO_MAX_REPEAT;
                    pos++;
                }
                val = (int)v;
                return true;
            };
            int lo = 0, hi = -1;
            bool hasLo = readInt(lo);
            if (pos < pat.size() && pat[pos] == '}') {
                if (hasLo) { pos++; minRep = lo; maxRep = lo; found = true; }
                else { pos = save; }
            } else if (pos < pat.size() && pat[pos] == ',') {
                pos++;
                bool hasHi = readInt(hi);
                if (pos < pat.size() && pat[pos] == '}' && (hasLo || hasHi)) {
                    pos++;
                    minRep = hasLo ? lo : 0;
                    maxRep = hasHi ? hi : -1;
                    if (maxRep >= 0 && maxRep < minRep) { err = "Invalid regex quantifier {m,n} with n < m"; return false; }
                    found = true;
                } else {
                    pos = save;
                }
            } else {
                pos = save;
            }
        }
        if (found && pos < pat.size() && pat[pos] == '?') pos++;
        return found;
    }

    bool parseAlt(std::vector<GrammarElement> &out) {
        if (!parseSeq(out)) return false;
        while (pos < pat.size() && pat[pos] == '|') {
            pos++;
            GrammarElement alt = {GE_ALT, 0u};
            out.push_back(alt);
            if (!parseSeq(out)) return false;
        }
        return true;
    }

    bool parseSeq(std::vector<GrammarElement> &out) {
        while (pos < pat.size()) {
            char c = pat[pos];
            if (c == '|' || c == ')') break;
            if (c == '^' || c == '$') {
                pos++;
                continue;
            }
            std::vector<GrammarElement> atom;
            if (c == '(') {
                pos++;
                if (pos + 1u < pat.size() && pat[pos] == '?' && pat[pos + 1u] == ':')
                    pos += 2u;
                std::vector<GrammarElement> sub;
                if (!parseAlt(sub)) return false;
                if (pos >= pat.size() || pat[pos] != ')') { err = "Unmatched '(' in regex"; return false; }
                pos++;
                bool hasAlt = false;
                for (size_t i = 0; i < sub.size(); i++) {
                    if (sub[i].type == GE_ALT) { hasAlt = true; break; }
                }
                if (hasAlt) {
                    uint32_t gr = gb.createAnonRule("rgrp");
                    gb.rules[gr] = sub;
                    GrammarElement endE = {GE_END, 0u};
                    gb.rules[gr].push_back(endE);
                    GrammarElement ref = {GE_RULE_REF, gr};
                    atom.push_back(ref);
                } else {
                    atom = sub;
                }
            } else if (c == '[') {
                if (!parseBracket(atom)) return false;
            } else if (c == '.') {
                pos++;
                std::vector<std::pair<uint32_t, uint32_t>> excl;
                excl.push_back(std::make_pair((uint32_t)'\n', (uint32_t)'\n'));
                excl.push_back(std::make_pair((uint32_t)'\r', (uint32_t)'\r'));
                atom = buildCharClass(excl, true);
            } else if (c == '\\') {
                if (pos + 1u < pat.size() &&
                    (pat[pos + 1u] == 'd' || pat[pos + 1u] == 'D' ||
                     pat[pos + 1u] == 'w' || pat[pos + 1u] == 'W' ||
                     pat[pos + 1u] == 's' || pat[pos + 1u] == 'S')) {
                    char code = pat[pos + 1u];
                    pos += 2u;
                    std::vector<std::pair<uint32_t, uint32_t>> sh;
                    bool shNeg = false;
                    addShorthandRanges(code, sh, shNeg);
                    atom = buildCharClass(sh, shNeg);
                } else {
                    pos++;
                    uint32_t cp = 0u;
                    if (!parseRegexCharEscape(cp)) return false;
                    if (jsonStringMode && (cp == '"' || cp == '\\' || cp < 0x20u)) {
                        std::string esc;
                        if (cp == '"') esc = "\\\"";
                        else if (cp == '\\') esc = "\\\\";
                        else if (cp == '\n') esc = "\\n";
                        else if (cp == '\r') esc = "\\r";
                        else if (cp == '\t') esc = "\\t";
                        else {
                            char buf[8];
                            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)cp);
                            esc = buf;
                        }
                        for (size_t i = 0; i < esc.size(); i++) {
                            GrammarElement el = {GE_CHAR, (uint8_t)esc[i]};
                            atom.push_back(el);
                        }
                    } else {
                        GrammarElement el = {GE_CHAR, cp};
                        atom.push_back(el);
                    }
                }
            } else if (c == '*' || c == '+' || c == '?') {
                err = std::string("Dangling quantifier '") + c + "' in regex";
                return false;
            } else {
                uint32_t cp = 0u;
                if (!decodeUtf8At(pat, pos, cp)) { err = "Invalid UTF-8 in regex"; return false; }
                GrammarElement el = {GE_CHAR, cp};
                atom.push_back(el);
            }

            int minRep = 1, maxRep = 1;
            if (parseQuantifier(minRep, maxRep)) {
                if (!err.empty()) return false;
                uint32_t qr = gb.wrapQuantifier(atom, minRep, maxRep);
                GrammarElement ref = {GE_RULE_REF, qr};
                out.push_back(ref);
            } else {
                GrammarBuilder::appendRule(out, atom);
            }
        }
        return true;
    }

    bool compile(uint32_t &outRuleId) {
        std::vector<GrammarElement> body;
        if (!parseAlt(body)) return false;
        if (pos != pat.size()) {
            err = "Unexpected trailing characters in regex";
            return false;
        }
        GrammarElement endE = {GE_END, 0u};
        body.push_back(endE);
        outRuleId = gb.createAnonRule("regex");
        gb.rules[outRuleId] = body;
        return true;
    }
};

// ---------------------------------------------------------------------------
// JSON Schema -> GBNF Compiler
// ---------------------------------------------------------------------------

static const char *JSON_BASE_GBNF =
    "ws ::= ( \" \" | \"\\n\" [ \\t]{0,16} )?\n"
    "json-value ::= json-object | json-array | json-string | json-number | json-boolean | json-null\n"
    "json-object ::= \"{\" ws ( json-kv ( ws \",\" ws json-kv )* )? ws \"}\"\n"
    "json-kv ::= json-string ws \":\" ws json-value\n"
    "json-array ::= \"[\" ws ( json-value ( ws \",\" ws json-value )* )? ws \"]\"\n"
    "json-string ::= \"\\\"\" json-char* \"\\\"\"\n"
    "json-char ::= [^\"\\\\\\x00-\\x1F] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4} )\n"
    "json-number ::= \"-\"? ( \"0\" | [1-9] [0-9]* ) ( \".\" [0-9]+ )? ( [eE] [+-]? [0-9]+ )?\n"
    "json-integer ::= \"-\"? ( \"0\" | [1-9] [0-9]* )\n"
    "json-uint ::= ( \"0\" | [1-9] [0-9]* )\n"
    "json-unumber ::= ( \"0\" | [1-9] [0-9]* ) ( \".\" [0-9]+ )? ( [eE] [+-]? [0-9]+ )?\n"
    "json-boolean ::= \"true\" | \"false\"\n"
    "json-null ::= \"null\"\n";

class JsonSchemaCompiler {
public:
    const nlohmann::json &rootSchema;
    std::ostringstream gbnf;
    std::map<std::string, std::string> refRuleNames;
    std::vector<std::pair<std::string, const nlohmann::json *>> pendingRefs;
    std::vector<std::pair<std::string, std::string>> regexPatternRules;
    int ruleCounter;
    std::string err;

    explicit JsonSchemaCompiler(const nlohmann::json &root)
        : rootSchema(root), gbnf(), refRuleNames(), pendingRefs(), regexPatternRules(), ruleCounter(0), err() {
        gbnf << JSON_BASE_GBNF;
    }

    std::string freshRule(const std::string &prefix) {
        std::ostringstream oss;
        oss << "s-" << prefix << "-" << (ruleCounter++);
        return oss.str();
    }

    const nlohmann::json *resolvePointer(const std::string &ref) const {
        if (ref.empty() || ref[0] != '#') return nullptr;
        const nlohmann::json *cur = &rootSchema;
        if (ref == "#") return cur;
        if (ref.size() < 2u || ref[1] != '/') return nullptr;
        size_t pos = 2u;
        while (pos <= ref.size()) {
            size_t slash = ref.find('/', pos);
            std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
            std::string key;
            for (size_t i = 0; i < seg.size(); i++) {
                if (seg[i] == '~' && i + 1u < seg.size()) {
                    if (seg[i + 1u] == '1') { key.push_back('/'); i++; continue; }
                    if (seg[i + 1u] == '0') { key.push_back('~'); i++; continue; }
                }
                key.push_back(seg[i]);
            }
            if (!cur->is_object() || !cur->contains(key)) return nullptr;
            cur = &(*cur)[key];
            if (slash == std::string::npos) break;
            pos = slash + 1u;
        }
        return cur;
    }

    std::string emitJsonLiteralExpr(const nlohmann::json &val) {
        if (val.is_null()) return "\"null\"";
        if (val.is_boolean()) return val.get<bool>() ? "\"true\"" : "\"false\"";
        if (val.is_number() || val.is_string()) {
            return gbnfEscapeLiteral(val.dump());
        }
        if (val.is_array()) {
            std::string s = "\"[\" ws ";
            for (size_t i = 0; i < val.size(); i++) {
                if (i > 0u) s += "\",\" ws ";
                s += emitJsonLiteralExpr(val[i]) + " ";
            }
            s += "ws \"]\"";
            return s;
        }
        if (val.is_object()) {
            std::string s = "\"{\" ws ";
            bool first = true;
            for (nlohmann::json::const_iterator it = val.begin(); it != val.end(); ++it) {
                if (!first) s += "\",\" ws ";
                first = false;
                s += gbnfEscapeLiteral(nlohmann::json(it.key()).dump()) + " ws \":\" ws " + emitJsonLiteralExpr(it.value()) + " ";
            }
            s += "ws \"}\"";
            return s;
        }
        return "json-value";
    }

    std::string emitFormatStringExpr(const std::string &fmt) {
        if (fmt == "date")
            return "\"\\\"\" [0-9]{4} \"-\" (\"0\" [1-9] | \"1\" [0-2]) \"-\" (\"0\" [1-9] | [12] [0-9] | \"3\" [01]) \"\\\"\"";
        if (fmt == "time")
            return "\"\\\"\" ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] (\".\" [0-9]+)? (\"Z\" | [+-] ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9])? \"\\\"\"";
        if (fmt == "date-time")
            return "\"\\\"\" [0-9]{4} \"-\" (\"0\" [1-9] | \"1\" [0-2]) \"-\" (\"0\" [1-9] | [12] [0-9] | \"3\" [01]) [Tt ] ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] (\".\" [0-9]+)? ([Zz] | [+-] ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9]) \"\\\"\"";
        if (fmt == "uuid")
            return "\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"";
        if (fmt == "email")
            return "\"\\\"\" [a-zA-Z0-9._%+\\-]+ \"@\" [a-zA-Z0-9.\\-]+ \".\" [a-zA-Z]{2,} \"\\\"\"";
        if (fmt == "ipv4")
            return "\"\\\"\" [0-9]{1,3} \".\" [0-9]{1,3} \".\" [0-9]{1,3} \".\" [0-9]{1,3} \"\\\"\"";
        if (fmt == "uri")
            return "\"\\\"\" [a-zA-Z][a-zA-Z0-9+.\\-]* \"://\" [^\"\\\\\\x00-\\x20]+ \"\\\"\"";
        return "";
    }

    std::string emitSchemaRule(const nlohmann::json &sc, const std::string &hintName) {
        if (sc.is_boolean()) {
            return sc.get<bool>() ? "json-value" : "";
        }
        if (!sc.is_object()) {
            err = "JSON schema node must be an object or boolean";
            return "";
        }

        if (sc.contains("$ref") && sc["$ref"].is_string()) {
            std::string ref = sc["$ref"].get<std::string>();
            std::map<std::string, std::string>::iterator it = refRuleNames.find(ref);
            if (it != refRuleNames.end()) return it->second;
            const nlohmann::json *target = resolvePointer(ref);
            if (target == nullptr) {
                err = "Unresolved JSON Schema $ref: " + ref;
                return "";
            }
            std::string rn = freshRule("ref");
            refRuleNames[ref] = rn;
            pendingRefs.push_back(std::make_pair(rn, target));
            return rn;
        }

        if (sc.contains("const")) {
            std::string rn = freshRule(hintName);
            gbnf << rn << " ::= " << emitJsonLiteralExpr(sc["const"]) << "\n";
            return rn;
        }

        if (sc.contains("enum") && sc["enum"].is_array() && !sc["enum"].empty()) {
            std::string rn = freshRule(hintName);
            gbnf << rn << " ::= ";
            for (size_t i = 0; i < sc["enum"].size(); i++) {
                if (i > 0u) gbnf << " | ";
                gbnf << "(" << emitJsonLiteralExpr(sc["enum"][i]) << ")";
            }
            gbnf << "\n";
            return rn;
        }

        const char *unionKey = sc.contains("anyOf") ? "anyOf" : (sc.contains("oneOf") ? "oneOf" : nullptr);
        if (unionKey != nullptr && sc[unionKey].is_array() && !sc[unionKey].empty()) {
            std::vector<std::string> alts;
            for (size_t i = 0; i < sc[unionKey].size(); i++) {
                std::string ar = emitSchemaRule(sc[unionKey][i], "alt");
                if (!err.empty()) return "";
                if (!ar.empty()) alts.push_back(ar);
            }
            if (alts.empty()) return "json-value";
            std::string rn = freshRule(hintName);
            gbnf << rn << " ::= ";
            for (size_t i = 0; i < alts.size(); i++) {
                if (i > 0u) gbnf << " | ";
                gbnf << alts[i];
            }
            gbnf << "\n";
            return rn;
        }

        if (sc.contains("allOf") && sc["allOf"].is_array() && !sc["allOf"].empty()) {
            if (sc["allOf"].size() == 1u) {
                return emitSchemaRule(sc["allOf"][0], hintName);
            }
            nlohmann::json merged = sc;
            merged.erase("allOf");
            for (size_t i = 0; i < sc["allOf"].size(); i++) {
                const nlohmann::json *sub = &sc["allOf"][i];
                if (sub->is_object() && sub->contains("$ref") && (*sub)["$ref"].is_string()) {
                    const nlohmann::json *t = resolvePointer((*sub)["$ref"].get<std::string>());
                    if (t != nullptr) sub = t;
                }
                if (!sub->is_object()) continue;
                if (sub->contains("type") && !merged.contains("type")) merged["type"] = (*sub)["type"];
                if (sub->contains("properties") && (*sub)["properties"].is_object()) {
                    if (!merged.contains("properties")) merged["properties"] = nlohmann::json::object();
                    for (nlohmann::json::const_iterator it = (*sub)["properties"].begin(); it != (*sub)["properties"].end(); ++it)
                        merged["properties"][it.key()] = it.value();
                }
                if (sub->contains("required") && (*sub)["required"].is_array()) {
                    if (!merged.contains("required")) merged["required"] = nlohmann::json::array();
                    for (size_t k = 0; k < (*sub)["required"].size(); k++)
                        merged["required"].push_back((*sub)["required"][k]);
                }
                if (sub->contains("additionalProperties") && (*sub)["additionalProperties"].is_boolean() &&
                    !(*sub)["additionalProperties"].get<bool>()) {
                    merged["additionalProperties"] = false;
                }
            }
            return emitSchemaRule(merged, hintName);
        }

        if (sc.contains("type") && sc["type"].is_array() && !sc["type"].empty()) {
            std::vector<std::string> alts;
            for (size_t i = 0; i < sc["type"].size(); i++) {
                if (!sc["type"][i].is_string()) continue;
                nlohmann::json sub = sc;
                sub["type"] = sc["type"][i];
                std::string ar = emitSchemaRule(sub, "talt");
                if (!err.empty()) return "";
                if (!ar.empty()) alts.push_back(ar);
            }
            if (alts.empty()) return "json-value";
            std::string rn = freshRule(hintName);
            gbnf << rn << " ::= ";
            for (size_t i = 0; i < alts.size(); i++) {
                if (i > 0u) gbnf << " | ";
                gbnf << alts[i];
            }
            gbnf << "\n";
            return rn;
        }

        std::string typ;
        if (sc.contains("type") && sc["type"].is_string()) {
            typ = sc["type"].get<std::string>();
        } else if (sc.contains("properties") || sc.contains("additionalProperties")) {
            typ = "object";
        } else if (sc.contains("items") || sc.contains("prefixItems")) {
            typ = "array";
        } else if (sc.contains("pattern") || sc.contains("format") || sc.contains("minLength") || sc.contains("maxLength")) {
            typ = "string";
        }

        if (typ == "null") return "json-null";
        if (typ == "boolean") return "json-boolean";
        if (typ == "integer") {
            bool nonNeg = (sc.contains("minimum") && sc["minimum"].is_number() && sc["minimum"].get<double>() >= 0.0) ||
                          (sc.contains("exclusiveMinimum") && sc["exclusiveMinimum"].is_number() && sc["exclusiveMinimum"].get<double>() >= 0.0);
            return nonNeg ? "json-uint" : "json-integer";
        }
        if (typ == "number") {
            bool nonNeg = (sc.contains("minimum") && sc["minimum"].is_number() && sc["minimum"].get<double>() >= 0.0) ||
                          (sc.contains("exclusiveMinimum") && sc["exclusiveMinimum"].is_number() && sc["exclusiveMinimum"].get<double>() >= 0.0);
            return nonNeg ? "json-unumber" : "json-number";
        }
        if (typ == "string") {
            if (sc.contains("pattern") && sc["pattern"].is_string()) {
                std::string patRule = freshRule("pat");
                regexPatternRules.push_back(std::make_pair(patRule, sc["pattern"].get<std::string>()));
                std::string rn = freshRule(hintName);
                gbnf << patRule << " ::= \"\"\n";
                gbnf << rn << " ::= \"\\\"\" " << patRule << " \"\\\"\"\n";
                return rn;
            }
            if (sc.contains("format") && sc["format"].is_string()) {
                std::string fe = emitFormatStringExpr(sc["format"].get<std::string>());
                if (!fe.empty()) {
                    std::string rn = freshRule(hintName);
                    gbnf << rn << " ::= " << fe << "\n";
                    return rn;
                }
            }
            if (sc.contains("minLength") || sc.contains("maxLength")) {
                int lo = (sc.contains("minLength") && sc["minLength"].is_number_integer()) ? std::max(0, sc["minLength"].get<int>()) : 0;
                int hi = (sc.contains("maxLength") && sc["maxLength"].is_number_integer()) ? std::max(lo, sc["maxLength"].get<int>()) : -1;
                if (lo > SO_MAX_REPEAT) lo = SO_MAX_REPEAT;
                if (hi > SO_MAX_REPEAT) hi = SO_MAX_REPEAT;
                std::string rn = freshRule(hintName);
                gbnf << rn << " ::= \"\\\"\" json-char{" << lo << ",";
                if (hi >= 0) gbnf << hi;
                gbnf << "} \"\\\"\"\n";
                return rn;
            }
            return "json-string";
        }
        if (typ == "array") {
            if (sc.contains("prefixItems") && sc["prefixItems"].is_array() && !sc["prefixItems"].empty()) {
                std::vector<std::string> elems;
                for (size_t i = 0; i < sc["prefixItems"].size(); i++) {
                    std::string er = emitSchemaRule(sc["prefixItems"][i], "tuple");
                    if (!err.empty()) return "";
                    elems.push_back(er);
                }
                std::string rn = freshRule(hintName);
                gbnf << rn << " ::= \"[\" ws ";
                for (size_t i = 0; i < elems.size(); i++) {
                    if (i > 0u) gbnf << "ws \",\" ws ";
                    gbnf << elems[i] << " ";
                }
                gbnf << "ws \"]\"\n";
                return rn;
            }
            std::string itemRule = "json-value";
            if (sc.contains("items") && (sc["items"].is_object() || sc["items"].is_boolean())) {
                itemRule = emitSchemaRule(sc["items"], "item");
                if (!err.empty()) return "";
            }
            int minIt = (sc.contains("minItems") && sc["minItems"].is_number_integer()) ? std::max(0, sc["minItems"].get<int>()) : 0;
            int maxIt = (sc.contains("maxItems") && sc["maxItems"].is_number_integer()) ? std::max(minIt, sc["maxItems"].get<int>()) : -1;
            if (minIt > SO_MAX_REPEAT) minIt = SO_MAX_REPEAT;
            if (maxIt > SO_MAX_REPEAT) maxIt = SO_MAX_REPEAT;

            std::string rn = freshRule(hintName);
            if (minIt == 0 && maxIt < 0) {
                gbnf << rn << " ::= \"[\" ws ( " << itemRule << " ( \",\" ws " << itemRule << " )* )? ws \"]\"\n";
            } else if (minIt == 0 && maxIt == 0) {
                gbnf << rn << " ::= \"[\" ws \"]\"\n";
            } else if (minIt == 0 && maxIt > 0) {
                gbnf << rn << " ::= \"[\" ws ( " << itemRule << " ( \",\" ws " << itemRule << " ){0," << (maxIt - 1) << "} )? ws \"]\"\n";
            } else if (maxIt < 0) {
                gbnf << rn << " ::= \"[\" ws " << itemRule;
                if (minIt > 1) gbnf << " ( \",\" ws " << itemRule << " ){" << (minIt - 1) << ",}";
                else gbnf << " ( \",\" ws " << itemRule << " )*";
                gbnf << " ws \"]\"\n";
            } else {
                gbnf << rn << " ::= \"[\" ws " << itemRule;
                if (maxIt > 1) gbnf << " ( \",\" ws " << itemRule << " ){" << (minIt - 1) << "," << (maxIt - 1) << "}";
                gbnf << " ws \"]\"\n";
            }
            return rn;
        }
        if (typ == "object") {
            bool hasProps = sc.contains("properties") && sc["properties"].is_object() && !sc["properties"].empty();
            bool allowAddl = true;
            std::string addlValRule = "json-value";
            if (sc.contains("additionalProperties")) {
                if (sc["additionalProperties"].is_boolean()) {
                    allowAddl = sc["additionalProperties"].get<bool>();
                } else if (sc["additionalProperties"].is_object()) {
                    allowAddl = true;
                    addlValRule = emitSchemaRule(sc["additionalProperties"], "addl");
                    if (!err.empty()) return "";
                }
            }
            if (!hasProps) {
                if (!allowAddl) {
                    std::string rn = freshRule(hintName);
                    gbnf << rn << " ::= \"{\" ws \"}\"\n";
                    return rn;
                }
                if (addlValRule == "json-value") return "json-object";
                std::string kv = freshRule("akv");
                gbnf << kv << " ::= json-string ws \":\" ws " << addlValRule << "\n";
                std::string rn = freshRule(hintName);
                gbnf << rn << " ::= \"{\" ws ( " << kv << " ( ws \",\" ws " << kv << " )* )? ws \"}\"\n";
                return rn;
            }

            std::set<std::string> reqSet;
            if (sc.contains("required") && sc["required"].is_array()) {
                for (size_t i = 0; i < sc["required"].size(); i++) {
                    if (sc["required"][i].is_string())
                        reqSet.insert(sc["required"][i].get<std::string>());
                }
            }

            std::vector<std::string> reqRules;
            std::vector<std::string> optRules;
            const nlohmann::json &props = sc["properties"];
            for (nlohmann::json::const_iterator it = props.begin(); it != props.end(); ++it) {
                std::string valRule = emitSchemaRule(it.value(), "prop");
                if (!err.empty()) return "";
                std::string kvRule = freshRule("kv");
                gbnf << kvRule << " ::= " << gbnfEscapeLiteral(nlohmann::json(it.key()).dump())
                     << " ws \":\" ws " << valRule << "\n";
                if (reqSet.find(it.key()) != reqSet.end())
                    reqRules.push_back(kvRule);
                else
                    optRules.push_back(kvRule);
            }

            std::string addlKvRule;
            if (allowAddl) {
                addlKvRule = freshRule("addlkv");
                gbnf << addlKvRule << " ::= json-string ws \":\" ws " << addlValRule << "\n";
            }

            std::string rn = freshRule(hintName);
            if (!reqRules.empty()) {
                std::string tailRule;
                if (allowAddl) {
                    tailRule = freshRule("tail");
                    gbnf << tailRule << " ::= ( ws \",\" ws " << addlKvRule << " )*\n";
                }
                for (int i = (int)optRules.size() - 1; i >= 0; i--) {
                    std::string nextTail = tailRule;
                    tailRule = freshRule("otail");
                    if (nextTail.empty()) {
                        gbnf << tailRule << " ::= ( ws \",\" ws " << optRules[(size_t)i] << " )?\n";
                    } else {
                        gbnf << tailRule << " ::= ws \",\" ws " << optRules[(size_t)i] << " " << nextTail << " | " << nextTail << "\n";
                    }
                }
                gbnf << rn << " ::= \"{\" ws ";
                for (size_t i = 0; i < reqRules.size(); i++) {
                    if (i > 0u) gbnf << "ws \",\" ws ";
                    gbnf << reqRules[i] << " ";
                }
                if (!tailRule.empty()) gbnf << tailRule << " ";
                gbnf << "ws \"}\"\n";
            } else {
                std::string tailRule;
                std::string startRule;
                if (allowAddl) {
                    tailRule = freshRule("tail");
                    gbnf << tailRule << " ::= ( ws \",\" ws " << addlKvRule << " )*\n";
                    startRule = freshRule("start");
                    gbnf << startRule << " ::= ( " << addlKvRule << " " << tailRule << " )?\n";
                }
                for (int i = (int)optRules.size() - 1; i >= 0; i--) {
                    std::string prevTail = tailRule;
                    std::string prevStart = startRule;
                    tailRule = freshRule("otail");
                    startRule = freshRule("ostart");
                    if (prevTail.empty()) {
                        gbnf << tailRule << " ::= ( ws \",\" ws " << optRules[(size_t)i] << " )?\n";
                        gbnf << startRule << " ::= ( " << optRules[(size_t)i] << " )?\n";
                    } else {
                        gbnf << tailRule << " ::= ws \",\" ws " << optRules[(size_t)i] << " " << prevTail << " | " << prevTail << "\n";
                        gbnf << startRule << " ::= " << optRules[(size_t)i] << " " << prevTail << " | " << prevStart << "\n";
                    }
                }
                gbnf << rn << " ::= \"{\" ws " << startRule << " ws \"}\"\n";
            }
            return rn;
        }

        return "json-value";
    }

    bool compile(Grammar &out) {
        std::string rootName = emitSchemaRule(rootSchema, "root");
        if (!err.empty()) return false;

        size_t idx = 0u;
        while (idx < pendingRefs.size()) {
            std::string rn = pendingRefs[idx].first;
            const nlohmann::json *target = pendingRefs[idx].second;
            idx++;
            std::string bodyRule = emitSchemaRule(*target, "refbody");
            if (!err.empty()) return false;
            gbnf << rn << " ::= " << bodyRule << "\n";
        }

        gbnf << "root ::= " << rootName << "\n";

        GrammarBuilder gb;
        std::string gbnfSrc = gbnf.str();
        GbnfParser parser(gbnfSrc, gb);
        uint32_t rootId = 0u;
        if (!parser.parseAll(rootId)) {
            err = "Internal JSON-schema GBNF error: " + parser.err;
            return false;
        }

        for (size_t i = 0; i < regexPatternRules.size(); i++) {
            const std::string &rname = regexPatternRules[i].first;
            const std::string &pat = regexPatternRules[i].second;
            uint32_t targetId = gb.getOrCreateRule(rname);
            RegexCompiler rc(pat, gb, true);
            uint32_t compiledId = 0u;
            if (!rc.compile(compiledId)) {
                err = "Invalid JSON schema string pattern '" + pat + "': " + rc.err;
                return false;
            }
            gb.rules[targetId] = gb.rules[compiledId];
        }

        out.rules = gb.rules;
        out.rootRule = rootId;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Pushdown NFA Grammar Execution Helpers
// ---------------------------------------------------------------------------

static bool matchCharElem(const std::vector<GrammarElement> &rule, uint32_t pos, uint32_t cp, uint32_t &nextPos) {
    const GrammarElement &first = rule[pos];
    if (first.type == GE_CHAR_ANY) {
        nextPos = pos + 1u;
        return cp <= SO_MAX_CODEPOINT;
    }
    const bool negated = (first.type == GE_CHAR_NOT);
    bool hit = false;
    uint32_t i = pos;
    while (i < (uint32_t)rule.size()) {
        const GrammarElement &e = rule[i];
        if (i > pos && e.type != GE_CHAR_ALT) break;
        uint32_t lo = e.value;
        uint32_t hi = lo;
        if (i + 1u < (uint32_t)rule.size() && rule[i + 1u].type == GE_CHAR_RNG_UPPER) {
            hi = rule[i + 1u].value;
            i += 2u;
        } else {
            i += 1u;
        }
        if (cp >= lo && cp <= hi) hit = true;
    }
    nextPos = i;
    return negated ? !hit : hit;
}

static bool rangeOverlapsCharElem(const std::vector<GrammarElement> &rule, uint32_t pos, uint32_t rLo, uint32_t rHi) {
    const GrammarElement &first = rule[pos];
    if (first.type == GE_CHAR_ANY) return rLo <= SO_MAX_CODEPOINT;
    const bool negated = (first.type == GE_CHAR_NOT);
    if (!negated) {
        uint32_t i = pos;
        while (i < (uint32_t)rule.size()) {
            const GrammarElement &e = rule[i];
            if (i > pos && e.type != GE_CHAR_ALT) break;
            uint32_t lo = e.value;
            uint32_t hi = lo;
            if (i + 1u < (uint32_t)rule.size() && rule[i + 1u].type == GE_CHAR_RNG_UPPER) {
                hi = rule[i + 1u].value;
                i += 2u;
            } else {
                i += 1u;
            }
            if (rLo <= hi && rHi >= lo) return true;
        }
        return false;
    }
    std::vector<std::pair<uint32_t, uint32_t>> excl;
    uint32_t i = pos;
    while (i < (uint32_t)rule.size()) {
        const GrammarElement &e = rule[i];
        if (i > pos && e.type != GE_CHAR_ALT) break;
        uint32_t lo = e.value;
        uint32_t hi = lo;
        if (i + 1u < (uint32_t)rule.size() && rule[i + 1u].type == GE_CHAR_RNG_UPPER) {
            hi = rule[i + 1u].value;
            i += 2u;
        } else {
            i += 1u;
        }
        if (rLo <= hi && rHi >= lo)
            excl.push_back(std::make_pair(std::max(rLo, lo), std::min(rHi, hi)));
    }
    if (excl.empty()) return true;
    std::sort(excl.begin(), excl.end());
    uint32_t cur = rLo;
    for (size_t k = 0; k < excl.size(); k++) {
        if (excl[k].first > cur) return true;
        if (excl[k].second >= rHi) return false;
        if (excl[k].second + 1u > cur) cur = excl[k].second + 1u;
    }
    return cur <= rHi;
}

static void expandStack(
    const Grammar &g,
    const std::vector<GrammarRulePos> &initStack,
    std::vector<std::vector<GrammarRulePos>> &outStacks) {
    std::vector<std::vector<GrammarRulePos>> work;
    work.push_back(initStack);

    while (!work.empty() && outStacks.size() < SO_MAX_STACKS) {
        std::vector<GrammarRulePos> st = work.back();
        work.pop_back();

        while (!st.empty()) {
            const GrammarRulePos &top = st.back();
            const std::vector<GrammarElement> &rule = g.rules[top.rule];
            if (top.pos >= (uint32_t)rule.size() || rule[top.pos].type == GE_END || rule[top.pos].type == GE_ALT) {
                st.pop_back();
            } else {
                break;
            }
        }

        if (st.empty()) {
            outStacks.push_back(st);
            continue;
        }

        const GrammarRulePos top = st.back();
        const GrammarElement &el = g.rules[top.rule][top.pos];
        if (el.type == GE_RULE_REF) {
            if (st.size() >= SO_MAX_STACK_DEPTH) continue;
            const uint32_t targetRule = el.value;
            bool cycle = false;
            for (size_t i = 0; i + 1u < st.size(); i++) {
                if (st[i].rule == targetRule && st[i].pos == 0u) { cycle = true; break; }
            }
            if (cycle) continue;

            std::vector<GrammarRulePos> base = st;
            base.back().pos += 1u;
            const std::vector<GrammarElement> &callerRule = g.rules[base.back().rule];
            if (base.back().pos >= (uint32_t)callerRule.size() ||
                callerRule[base.back().pos].type == GE_END ||
                callerRule[base.back().pos].type == GE_ALT) {
                base.pop_back();
            }

            const std::vector<GrammarElement> &tr = g.rules[targetRule];
            uint32_t p = 0u;
            while (p < (uint32_t)tr.size()) {
                std::vector<GrammarRulePos> branch = base;
                GrammarRulePos rp = {targetRule, p};
                branch.push_back(rp);
                work.push_back(branch);
                while (p < (uint32_t)tr.size() && tr[p].type != GE_ALT && tr[p].type != GE_END) p++;
                if (p >= (uint32_t)tr.size() || tr[p].type == GE_END) break;
                p++;
            }
        } else {
            outStacks.push_back(st);
        }
    }
}

static void dedupStacks(std::vector<std::vector<GrammarRulePos>> &stacks) {
    if (stacks.size() <= 1u) return;
    std::sort(stacks.begin(), stacks.end());
    stacks.erase(std::unique(stacks.begin(), stacks.end()), stacks.end());
    if (stacks.size() > SO_MAX_STACKS) stacks.resize(SO_MAX_STACKS);
}

static GrammarState buildInitialState(const Grammar &g) {
    GrammarState st;
    if (g.empty()) return st;
    const std::vector<GrammarElement> &root = g.rules[g.rootRule];
    uint32_t p = 0u;
    while (p < (uint32_t)root.size()) {
        std::vector<GrammarRulePos> init;
        GrammarRulePos rp = {g.rootRule, p};
        init.push_back(rp);
        expandStack(g, init, st.stacks);
        while (p < (uint32_t)root.size() && root[p].type != GE_ALT && root[p].type != GE_END) p++;
        if (p >= (uint32_t)root.size() || root[p].type == GE_END) break;
        p++;
    }
    dedupStacks(st.stacks);
    return st;
}

static bool advanceStateByCodepoint(const Grammar &g, const GrammarState &in, uint32_t cp, GrammarState &out) {
    out.stacks.clear();
    out.utf8Len = 0u;
    out.utf8Need = 0u;
    for (size_t i = 0; i < in.stacks.size(); i++) {
        const std::vector<GrammarRulePos> &st = in.stacks[i];
        if (st.empty()) continue;
        const GrammarRulePos &top = st.back();
        uint32_t nextPos = top.pos;
        if (matchCharElem(g.rules[top.rule], top.pos, cp, nextPos)) {
            std::vector<GrammarRulePos> nextSt = st;
            nextSt.back().pos = nextPos;
            expandStack(g, nextSt, out.stacks);
        }
    }
    dedupStacks(out.stacks);
    return !out.stacks.empty();
}

static bool stateAcceptsRange(const Grammar &g, const GrammarState &in, uint32_t rLo, uint32_t rHi) {
    for (size_t i = 0; i < in.stacks.size(); i++) {
        const std::vector<GrammarRulePos> &st = in.stacks[i];
        if (st.empty()) continue;
        const GrammarRulePos &top = st.back();
        if (rangeOverlapsCharElem(g.rules[top.rule], top.pos, rLo, rHi))
            return true;
    }
    return false;
}

static bool utf8PartialRange(const uint8_t *buf, uint8_t len, uint8_t need, uint32_t &minCp, uint32_t &maxCp) {
    uint32_t prefix = 0u;
    if (need == 2u) {
        if (buf[0] < 0xC2u || buf[0] > 0xDFu) return false;
        prefix = (uint32_t)(buf[0] & 0x1Fu);
    } else if (need == 3u) {
        if (buf[0] < 0xE0u || buf[0] > 0xEFu) return false;
        prefix = (uint32_t)(buf[0] & 0x0Fu);
    } else if (need == 4u) {
        if (buf[0] < 0xF0u || buf[0] > 0xF4u) return false;
        prefix = (uint32_t)(buf[0] & 0x07u);
    } else {
        return false;
    }
    for (uint8_t i = 1u; i < len; i++) {
        if ((buf[i] & 0xC0u) != 0x80u) return false;
        if (i == 1u) {
            if (need == 3u && buf[0] == 0xE0u && buf[1] < 0xA0u) return false;
            if (need == 3u && buf[0] == 0xEDu && buf[1] > 0x9Fu) return false;
            if (need == 4u && buf[0] == 0xF0u && buf[1] < 0x90u) return false;
            if (need == 4u && buf[0] == 0xF4u && buf[1] > 0x8Fu) return false;
        }
        prefix = (prefix << 6) | (uint32_t)(buf[i] & 0x3Fu);
    }
    const uint32_t remBits = (uint32_t)(need - len) * 6u;
    minCp = prefix << remBits;
    maxCp = minCp | ((1u << remBits) - 1u);
    if (need == 3u && buf[0] == 0xE0u && minCp < 0x800u) minCp = 0x800u;
    if (need == 3u && buf[0] == 0xEDu && maxCp > 0xD7FFu) maxCp = 0xD7FFu;
    if (need == 4u && buf[0] == 0xF0u && minCp < 0x10000u) minCp = 0x10000u;
    if (need == 4u && maxCp > SO_MAX_CODEPOINT) maxCp = SO_MAX_CODEPOINT;
    return minCp <= maxCp;
}

static std::vector<size_t> buildKmpFailure(const std::vector<int> &seq) {
    std::vector<size_t> fail(seq.size(), 0u);
    size_t k = 0u;
    for (size_t i = 1u; i < seq.size(); i++) {
        while (k > 0u && seq[i] != seq[k]) k = fail[k - 1u];
        if (seq[i] == seq[k]) k++;
        fail[i] = k;
    }
    return fail;
}

} // namespace

// ---------------------------------------------------------------------------
// Public Compiler Entrypoints
// ---------------------------------------------------------------------------

bool parseGbnf(const std::string &src, Grammar &out, std::string &err) {
    GrammarBuilder gb;
    GbnfParser parser(src, gb);
    uint32_t rootId = 0u;
    if (!parser.parseAll(rootId)) {
        err = parser.err;
        return false;
    }
    out.rules = gb.rules;
    out.rootRule = rootId;
    return true;
}

bool compileRegexToGrammar(const std::string &pattern, Grammar &out, std::string &err) {
    GrammarBuilder gb;
    RegexCompiler rc(pattern, gb, false);
    uint32_t rootId = 0u;
    if (!rc.compile(rootId)) {
        err = rc.err;
        return false;
    }
    out.rules = gb.rules;
    out.rootRule = rootId;
    return true;
}

bool compileJsonObjectGrammar(Grammar &out) {
    std::string src = std::string(JSON_BASE_GBNF) + "root ::= json-object\n";
    std::string err;
    return parseGbnf(src, out, err);
}

bool compileJsonSchemaToGrammar(const nlohmann::json &schema, Grammar &out, std::string &err) {
    JsonSchemaCompiler comp(schema);
    if (!comp.compile(out)) {
        err = comp.err;
        return false;
    }
    return true;
}

bool compileStructuredOutput(const StructuredOutputSpec &spec, Grammar &out, std::string &err) {
    switch (spec.type) {
        case SO_JSON_OBJECT:
            if (!compileJsonObjectGrammar(out)) {
                err = "Failed to compile built-in JSON object grammar";
                return false;
            }
            return true;
        case SO_JSON_SCHEMA:
            return compileJsonSchemaToGrammar(spec.jsonSchema, out, err);
        case SO_REGEX:
            return compileRegexToGrammar(spec.pattern, out, err);
        case SO_EBNF:
            return parseGbnf(spec.pattern, out, err);
        default:
            err = "Unsupported structured output type";
            return false;
    }
}

// ---------------------------------------------------------------------------
// VocabTrie
// ---------------------------------------------------------------------------

VocabTrie::VocabTrie() : vocabSz(0u), tokPtrs(), tokLens(), specialFlags(), eosIds(), nodes(), edges(), trieTokens() {}

void VocabTrie::build(const Tokenizer *tokenizer) {
    vocabSz = tokenizer->vocabSize;
    tokPtrs.resize(vocabSz);
    tokLens.resize(vocabSz);
    specialFlags.assign(vocabSz, 0u);
    eosIds = tokenizer->eosTokenIds;

    const unsigned int regSize = tokenizer->getRegularVocabSize();

    struct BuildNode {
        std::vector<std::pair<uint8_t, uint32_t>> children;
        std::vector<int> tokens;
    };
    std::vector<BuildNode> bnodes;
    bnodes.reserve(vocabSz * 2u);
    bnodes.push_back(BuildNode());

    for (unsigned int i = 0u; i < vocabSz; i++) {
        const char *s = tokenizer->vocab[i];
        const unsigned int len = tokenizer->getVocabLength((int)i);
        tokPtrs[i] = s;
        tokLens[i] = len;

        bool special = (i >= regSize) || ((int)i == tokenizer->bosId) || isEos((int)i);
        if (!special && len >= 5u) {
            const uint8_t *u = (const uint8_t *)s;
            if (u[0] == '<' && u[1] == '|' && u[len - 2u] == '|' && u[len - 1u] == '>') {
                special = true;
            } else if (len >= 8u && u[0] == '<' &&
                       u[1] == 0xEFu && u[2] == 0xBDu && u[3] == 0x9Cu &&
                       u[len - 4u] == 0xEFu && u[len - 3u] == 0xBDu && u[len - 2u] == 0x9Cu &&
                       u[len - 1u] == '>') {
                special = true;
            }
        }
        if (special || len == 0u) {
            specialFlags[i] = 1u;
            continue;
        }

        uint32_t cur = 0u;
        const uint8_t *bytes = (const uint8_t *)s;
        for (unsigned int k = 0u; k < len; k++) {
            const uint8_t b = bytes[k];
            uint32_t next = UINT32_MAX;
            const std::vector<std::pair<uint8_t, uint32_t>> &ch = bnodes[cur].children;
            for (size_t e = 0; e < ch.size(); e++) {
                if (ch[e].first == b) { next = ch[e].second; break; }
            }
            if (next == UINT32_MAX) {
                next = (uint32_t)bnodes.size();
                bnodes.push_back(BuildNode());
                bnodes[cur].children.push_back(std::make_pair(b, next));
            }
            cur = next;
        }
        bnodes[cur].tokens.push_back((int)i);
    }

    nodes.resize(bnodes.size());
    edges.clear();
    trieTokens.clear();
    edges.reserve(bnodes.size());
    trieTokens.reserve(vocabSz);
    for (size_t i = 0; i < bnodes.size(); i++) {
        std::sort(bnodes[i].children.begin(), bnodes[i].children.end());
        nodes[i].edgeStart = (uint32_t)edges.size();
        nodes[i].edgeCount = (uint16_t)bnodes[i].children.size();
        for (size_t e = 0; e < bnodes[i].children.size(); e++) {
            Edge ed = {bnodes[i].children[e].first, bnodes[i].children[e].second};
            edges.push_back(ed);
        }
        nodes[i].tokStart = (uint32_t)trieTokens.size();
        nodes[i].tokCount = (uint16_t)bnodes[i].tokens.size();
        for (size_t t = 0; t < bnodes[i].tokens.size(); t++) {
            trieTokens.push_back(bnodes[i].tokens[t]);
        }
    }
}

// ---------------------------------------------------------------------------
// GrammarState
// ---------------------------------------------------------------------------

bool GrammarState::isEosAllowed() const {
    if (utf8Len != 0u) return false;
    for (size_t i = 0; i < stacks.size(); i++) {
        if (stacks[i].empty()) return true;
    }
    return false;
}

bool GrammarState::hasNonEmptyStack() const {
    for (size_t i = 0; i < stacks.size(); i++) {
        if (!stacks[i].empty()) return true;
    }
    return false;
}

bool GrammarState::advanceByte(const Grammar &g, uint8_t b, GrammarState &out) const {
    if (utf8Len == 0u) {
        if (b < 0x80u) {
            return advanceStateByCodepoint(g, *this, (uint32_t)b, out);
        }
        uint8_t need = 0u;
        if (b >= 0xC2u && b <= 0xDFu) need = 2u;
        else if (b >= 0xE0u && b <= 0xEFu) need = 3u;
        else if (b >= 0xF0u && b <= 0xF4u) need = 4u;
        else return false;

        uint8_t tmp[4] = {b, 0u, 0u, 0u};
        uint32_t minCp = 0u, maxCp = 0u;
        if (!utf8PartialRange(tmp, 1u, need, minCp, maxCp)) return false;
        if (!stateAcceptsRange(g, *this, minCp, maxCp)) return false;

        out = *this;
        out.utf8Buf[0] = b;
        out.utf8Len = 1u;
        out.utf8Need = need;
        return true;
    }

    if ((b & 0xC0u) != 0x80u) return false;
    uint8_t tmp[4] = {utf8Buf[0], utf8Buf[1], utf8Buf[2], utf8Buf[3]};
    tmp[utf8Len] = b;
    const uint8_t nextLen = (uint8_t)(utf8Len + 1u);
    uint32_t minCp = 0u, maxCp = 0u;
    if (!utf8PartialRange(tmp, nextLen, utf8Need, minCp, maxCp)) return false;

    if (nextLen == utf8Need) {
        return advanceStateByCodepoint(g, *this, minCp, out);
    }
    if (!stateAcceptsRange(g, *this, minCp, maxCp)) return false;
    out = *this;
    out.utf8Buf[utf8Len] = b;
    out.utf8Len = nextLen;
    return true;
}

void GrammarState::computeAllowedBytes(const Grammar &g, uint64_t mask[4]) const {
    mask[0] = mask[1] = mask[2] = mask[3] = 0ull;
    if (!hasNonEmptyStack()) return;

    auto setBit = [&](uint8_t b) {
        mask[b >> 6] |= (1ull << (b & 63u));
    };

    if (utf8Len == 0u) {
        for (size_t s = 0; s < stacks.size(); s++) {
            const std::vector<GrammarRulePos> &st = stacks[s];
            if (st.empty()) continue;
            const GrammarRulePos &top = st.back();
            const std::vector<GrammarElement> &rule = g.rules[top.rule];
            const GrammarElement &first = rule[top.pos];
            if (first.type == GE_CHAR_ANY) {
                mask[0] = ~0ull;
                mask[1] = ~0ull;
                for (uint32_t b = 0xC2u; b <= 0xF4u; b++) setBit((uint8_t)b);
                return;
            }
            const bool negated = (first.type == GE_CHAR_NOT);
            uint64_t m0 = 0ull, m1 = 0ull;
            bool hasHighRange = false;
            uint32_t i = top.pos;
            while (i < (uint32_t)rule.size()) {
                const GrammarElement &e = rule[i];
                if (i > top.pos && e.type != GE_CHAR_ALT) break;
                uint32_t lo = e.value;
                uint32_t hi = lo;
                if (i + 1u < (uint32_t)rule.size() && rule[i + 1u].type == GE_CHAR_RNG_UPPER) {
                    hi = rule[i + 1u].value;
                    i += 2u;
                } else {
                    i += 1u;
                }
                if (lo < 128u) {
                    const uint32_t hiA = std::min<uint32_t>(hi, 127u);
                    for (uint32_t c = lo; c <= hiA; c++) {
                        if (c < 64u) m0 |= (1ull << c);
                        else m1 |= (1ull << (c - 64u));
                    }
                }
                if (hi >= 128u) hasHighRange = true;
            }
            if (negated) {
                mask[0] |= ~m0;
                mask[1] |= ~m1;
                for (uint32_t b = 0xC2u; b <= 0xF4u; b++) {
                    if ((mask[b >> 6] >> (b & 63u)) & 1ull) continue;
                    uint8_t need = (b <= 0xDFu) ? 2u : (b <= 0xEFu ? 3u : 4u);
                    uint8_t tmp[4] = {(uint8_t)b, 0u, 0u, 0u};
                    uint32_t lo = 0u, hi = 0u;
                    if (utf8PartialRange(tmp, 1u, need, lo, hi) && rangeOverlapsCharElem(rule, top.pos, lo, hi))
                        setBit((uint8_t)b);
                }
            } else {
                mask[0] |= m0;
                mask[1] |= m1;
                if (hasHighRange) {
                    for (uint32_t b = 0xC2u; b <= 0xF4u; b++) {
                        if ((mask[b >> 6] >> (b & 63u)) & 1ull) continue;
                        uint8_t need = (b <= 0xDFu) ? 2u : (b <= 0xEFu ? 3u : 4u);
                        uint8_t tmp[4] = {(uint8_t)b, 0u, 0u, 0u};
                        uint32_t lo = 0u, hi = 0u;
                        if (utf8PartialRange(tmp, 1u, need, lo, hi) && rangeOverlapsCharElem(rule, top.pos, lo, hi))
                            setBit((uint8_t)b);
                    }
                }
            }
        }
        return;
    }

    uint8_t tmp[4] = {utf8Buf[0], utf8Buf[1], utf8Buf[2], utf8Buf[3]};
    const uint8_t nextLen = (uint8_t)(utf8Len + 1u);
    for (uint32_t b = 0x80u; b <= 0xBFu; b++) {
        tmp[utf8Len] = (uint8_t)b;
        uint32_t lo = 0u, hi = 0u;
        if (utf8PartialRange(tmp, nextLen, utf8Need, lo, hi) && stateAcceptsRange(g, *this, lo, hi))
            setBit((uint8_t)b);
    }
}

// ---------------------------------------------------------------------------
// StructuredOutputMatcher
// ---------------------------------------------------------------------------

StructuredOutputMatcher::StructuredOutputMatcher(
    const Grammar &g,
    const VocabTrie *vocabTrie,
    const std::vector<int> &triggers,
    int boundTok)
    : grammar(g),
      trie(vocabTrie),
      triggerTokens(triggers),
      triggerFailure(buildKmpFailure(triggers)),
      boundTokenId(boundTok),
      curState(buildInitialState(g)),
      triggerProgress(0u),
      tokensAfterBound(-1),
      tokensAfterEos(-1),
      history() {
    history.reserve(64u);
}

bool StructuredOutputMatcher::isConstrained() const {
    return boundFired() || !triggerPending();
}

bool StructuredOutputMatcher::isFinished() const {
    return tokensAfterEos >= 0;
}

bool StructuredOutputMatcher::isEosAllowed() const {
    if (!isConstrained() || isFinished()) return true;
    if (boundFired() && triggerPending()) return false;
    return curState.isEosAllowed();
}

bool StructuredOutputMatcher::advanceTokenState(int tokenId, GrammarState &outState) const {
    if (trie->isEos(tokenId)) {
        if (!curState.isEosAllowed()) return false;
        outState = curState;
        return true;
    }
    if (trie->isSpecial(tokenId)) return false;

    unsigned int len = 0u;
    const char *bytes = trie->tokenBytes(tokenId, len);
    if (bytes == nullptr || len == 0u) return false;

    GrammarState st = curState;
    for (unsigned int i = 0u; i < len; i++) {
        GrammarState next;
        if (!st.advanceByte(grammar, (uint8_t)bytes[i], next))
            return false;
        st = next;
    }
    outState = st;
    return true;
}

bool StructuredOutputMatcher::isTokenAllowed(int tokenId) const {
    if (isFinished()) return true;
    if (triggerPending()) {
        if (boundFired()) return tokenId == triggerTokens[triggerProgress];
        return true;
    }
    GrammarState dummy;
    return advanceTokenState(tokenId, dummy);
}

bool StructuredOutputMatcher::acceptToken(int tokenId) {
    Snapshot snap;
    snap.state = curState;
    snap.triggerProgress = triggerProgress;
    snap.tokensAfterBound = tokensAfterBound;
    snap.tokensAfterEos = tokensAfterEos;

    if (triggerPending()) {
        if (boundFired()) {
            if (tokenId != triggerTokens[triggerProgress]) return false;
            history.push_back(snap);
            triggerProgress++;
            tokensAfterBound++;
            return true;
        }
        history.push_back(snap);
        size_t prog = triggerProgress;
        while (prog > 0u && tokenId != triggerTokens[prog]) prog = triggerFailure[prog - 1u];
        if (tokenId == triggerTokens[prog]) prog++;
        triggerProgress = prog;
        if (boundTokenId >= 0 && tokenId == boundTokenId) tokensAfterBound = 0;
        return true;
    }

    if (isFinished()) {
        history.push_back(snap);
        tokensAfterEos++;
        return true;
    }

    GrammarState nextState;
    if (!advanceTokenState(tokenId, nextState)) return false;

    history.push_back(snap);
    curState = nextState;
    if (boundFired()) tokensAfterBound++;
    if (trie->isEos(tokenId)) tokensAfterEos = 0;
    return true;
}

void StructuredOutputMatcher::rollback(size_t ckpt) {
    if (ckpt >= history.size()) return;
    const Snapshot &snap = history[ckpt];
    curState = snap.state;
    triggerProgress = snap.triggerProgress;
    tokensAfterBound = snap.tokensAfterBound;
    tokensAfterEos = snap.tokensAfterEos;
    history.resize(ckpt);
}

void StructuredOutputMatcher::dfsTrie(uint32_t nodeIdx, const GrammarState &st, std::vector<int> &outTokens) const {
    const std::vector<VocabTrie::Node> &nodes = trie->getNodes();
    const std::vector<VocabTrie::Edge> &edges = trie->getEdges();
    const std::vector<int> &ttoks = trie->getTrieTokens();

    const VocabTrie::Node &nd = nodes[nodeIdx];
    if (nodeIdx > 0u && nd.tokCount > 0u) {
        for (uint16_t t = 0u; t < nd.tokCount; t++)
            outTokens.push_back(ttoks[nd.tokStart + t]);
    }
    if (nd.edgeCount == 0u || !st.hasNonEmptyStack()) return;

    uint64_t mask[4];
    st.computeAllowedBytes(grammar, mask);
    if ((mask[0] | mask[1] | mask[2] | mask[3]) == 0ull) return;

    for (uint16_t e = 0u; e < nd.edgeCount; e++) {
        const VocabTrie::Edge &ed = edges[nd.edgeStart + e];
        if (((mask[ed.byte >> 6] >> (ed.byte & 63u)) & 1ull) == 0ull) continue;
        GrammarState next;
        if (st.advanceByte(grammar, ed.byte, next))
            dfsTrie(ed.child, next, outTokens);
    }
}

void StructuredOutputMatcher::collectAllowedTokens(std::vector<int> &outTokens) const {
    outTokens.clear();
    if (isFinished() || !isConstrained()) return;
    if (boundFired() && triggerPending()) {
        outTokens.push_back(triggerTokens[triggerProgress]);
        return;
    }
    if (curState.isEosAllowed()) {
        const std::vector<int> &eids = trie->getEosIds();
        for (size_t i = 0; i < eids.size(); i++) outTokens.push_back(eids[i]);
    }
    if (curState.hasNonEmptyStack() && !trie->getNodes().empty()) {
        dfsTrie(0u, curState, outTokens);
    }
}

unsigned int StructuredOutputMatcher::getConstrainedProbs(
    const float *logits,
    unsigned int nNodes,
    unsigned int topKLogits,
    bool compactLogits,
    const Sampler *sampler,
    bool greedy,
    int *outTokens,
    float *outProbs,
    unsigned int maxOut) const {
    const unsigned int vocabSize = trie->vocabSize();
    const float temp = (sampler != nullptr && !greedy) ? sampler->getTemp() : 0.0f;
    const float topp = (sampler != nullptr) ? sampler->getTopp() : 1.0f;
    const bool isGreedy = greedy || temp <= 0.0f;
    const unsigned int cap = std::min<unsigned int>(maxOut, 256u);

    if (boundFired() && triggerPending()) {
        outTokens[0] = triggerTokens[triggerProgress];
        outProbs[0] = 1.0f;
        return 1u;
    }

    if (isConstrained() && !isFinished() && !curState.hasNonEmptyStack() && curState.isEosAllowed()) {
        const int eos = trie->primaryEos();
        outTokens[0] = (eos >= 0) ? eos : 0;
        outProbs[0] = 1.0f;
        return 1u;
    }

    struct Cand { float v; int idx; };
    const bool sliced = (nNodes > 1u) && (compactLogits || topKLogits > 0u);
    const unsigned int scanLen = sliced ? (vocabSize / nNodes) : vocabSize;
    const unsigned int workerPairs = compactLogits ? 1u : topKLogits;

    auto gatherGlobalTopM = [&](unsigned int M, std::vector<Cand> &cands) {
        const unsigned int K = std::min(std::min(M, scanLen), 256u);
        Cand heap[256];
        for (unsigned int i = 0u; i < K; i++) {
            heap[i].v = logits[i];
            heap[i].idx = (int)i;
        }
        auto siftDown = [&](unsigned int idx) {
            while (true) {
                unsigned int l = 2u * idx + 1u;
                if (l >= K) break;
                unsigned int sm = l;
                unsigned int r = l + 1u;
                if (r < K && heap[r].v < heap[l].v) sm = r;
                if (heap[idx].v <= heap[sm].v) break;
                std::swap(heap[idx], heap[sm]);
                idx = sm;
            }
        };
        for (int i = (int)(K / 2u) - 1; i >= 0; i--) siftDown((unsigned int)i);
        float thresh = heap[0].v;
        for (unsigned int i = K; i < scanLen; i++) {
            const float v = logits[i];
            if (v > thresh) {
                heap[0].v = v;
                heap[0].idx = (int)i;
                siftDown(0u);
                thresh = heap[0].v;
            }
        }
        cands.clear();
        cands.reserve((size_t)K + (sliced ? (size_t)(nNodes - 1u) * workerPairs : 0u));
        for (unsigned int i = 0u; i < K; i++) cands.push_back(heap[i]);
        if (sliced) {
            for (unsigned int w = 1u; w < nNodes; w++) {
                const float *wl = logits + (size_t)w * scanLen;
                for (unsigned int j = 0u; j < workerPairs; j++) {
                    Cand c;
                    c.v = wl[2u * j];
                    c.idx = (int)wl[2u * j + 1u];
                    cands.push_back(c);
                }
            }
        }
        if (sampler != nullptr && sampler->hasPenalties()) {
            for (size_t i = 0; i < cands.size(); i++) {
                const float pen = sampler->getTokenPenalty(cands[i].idx);
                if (pen != 0.0f) cands[i].v -= pen;
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
            return a.v > b.v || (a.v == b.v && a.idx < b.idx);
        });
    };

    auto finalizeDist = [&](const std::vector<Cand> &valid) -> unsigned int {
        if (valid.empty()) {
            const int eos = trie->primaryEos();
            outTokens[0] = (eos >= 0) ? eos : 0;
            outProbs[0] = 1.0f;
            return 1u;
        }
        if (isGreedy) {
            outTokens[0] = valid[0].idx;
            outProbs[0] = 1.0f;
            return 1u;
        }
        size_t keep = std::min<size_t>(cap, valid.size());
        float probs[256];
        const float maxL = valid[0].v / temp;
        float sum = 0.0f;
        for (size_t i = 0; i < keep; i++) {
            probs[i] = std::exp(valid[i].v / temp - maxL);
            sum += probs[i];
        }
        const float invSum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (size_t i = 0; i < keep; i++) probs[i] *= invSum;

        const float minp = (sampler != nullptr) ? sampler->getMinp() : 0.0f;
        if (minp > 0.0f && minp < 1.0f && keep > 1u) {
            const float minThresh = minp * probs[0];
            size_t minKeep = 1u;
            float keptSum = probs[0];
            while (minKeep < keep && probs[minKeep] >= minThresh) {
                keptSum += probs[minKeep];
                minKeep++;
            }
            const float invKept = (keptSum > 0.0f) ? (1.0f / keptSum) : 1.0f;
            for (size_t i = 0; i < minKeep; i++) probs[i] *= invKept;
            keep = minKeep;
        }

        if (topp <= 0.0f || topp >= 1.0f) {
            for (size_t i = 0; i < keep; i++) {
                outTokens[i] = valid[i].idx;
                outProbs[i] = probs[i];
            }
            return (unsigned int)keep;
        }
        float cum = 0.0f;
        size_t lastIdx = keep - 1u;
        for (size_t i = 0; i < keep; i++) {
            cum += probs[i];
            if (cum > topp) { lastIdx = i; break; }
        }
        const float invCum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
        for (size_t i = 0; i <= lastIdx; i++) {
            outTokens[i] = valid[i].idx;
            outProbs[i] = probs[i] * invCum;
        }
        return (unsigned int)(lastIdx + 1u);
    };

    if (!isConstrained() || isFinished()) {
        if (sliced && topKLogits > 0u && sampler != nullptr && !isGreedy) {
            return sampler->getTopKProbs(logits, nNodes, topKLogits, outTokens, outProbs);
        }
        std::vector<Cand> cands;
        gatherGlobalTopM(isGreedy ? 1u : std::max<unsigned int>(64u, cap), cands);
        return finalizeDist(cands);
    }

    // Fast path: check top-M global candidates first
    const unsigned int fastM = isGreedy ? 64u : std::max<unsigned int>(64u, topKLogits);
    std::vector<Cand> topCands;
    gatherGlobalTopM(fastM, topCands);
    const float tailLogit = topCands.empty() ? -1e30f : topCands[std::min<size_t>(fastM, topCands.size()) - 1u].v;

    std::vector<Cand> fastValid;
    fastValid.reserve(64u);
    for (size_t i = 0; i < topCands.size(); i++) {
        if (isTokenAllowed(topCands[i].idx)) {
            fastValid.push_back(topCands[i]);
            if (isGreedy) {
                return finalizeDist(fastValid);
            }
        }
    }
    if (!fastValid.empty() && !isGreedy) {
        if ((fastValid[0].v - tailLogit) >= 12.0f * temp) {
            return finalizeDist(fastValid);
        }
    }

    // Full exact fallback: byte-trie DFS
    std::vector<int> allowed;
    collectAllowedTokens(allowed);
    if (allowed.empty()) {
        const int eos = trie->primaryEos();
        outTokens[0] = (eos >= 0) ? eos : 0;
        outProbs[0] = 1.0f;
        return 1u;
    }

    std::unordered_map<int, float> workerMap;
    if (sliced) {
        workerMap.reserve((size_t)(nNodes - 1u) * workerPairs * 2u);
        for (unsigned int w = 1u; w < nNodes; w++) {
            const float *wl = logits + (size_t)w * scanLen;
            for (unsigned int j = 0u; j < workerPairs; j++) {
                workerMap[(int)wl[2u * j + 1u]] = wl[2u * j];
            }
        }
    }

    std::vector<Cand> exactValid;
    exactValid.reserve(std::min<size_t>(allowed.size(), 1024u));
    for (size_t i = 0; i < allowed.size(); i++) {
        const int tid = allowed[i];
        if (tid < 0 || (unsigned int)tid >= vocabSize) continue;
        if (!sliced || (unsigned int)tid < scanLen) {
            Cand c = {logits[tid], tid};
            exactValid.push_back(c);
        } else {
            std::unordered_map<int, float>::const_iterator it = workerMap.find(tid);
            if (it != workerMap.end()) {
                Cand c = {it->second, tid};
                exactValid.push_back(c);
            }
        }
    }

    if (exactValid.empty()) {
        for (size_t i = 0; i < allowed.size() && i < 64u; i++) {
            Cand c = {-1e9f, allowed[i]};
            exactValid.push_back(c);
        }
    }

    const size_t sortKeep = std::min<size_t>(cap, exactValid.size());
    std::partial_sort(exactValid.begin(), exactValid.begin() + sortKeep, exactValid.end(),
        [](const Cand &a, const Cand &b) {
            return a.v > b.v || (a.v == b.v && a.idx < b.idx);
        });
    exactValid.resize(sortKeep);
    return finalizeDist(exactValid);
}

int StructuredOutputMatcher::sampleToken(
    const float *logits,
    unsigned int nNodes,
    unsigned int topKLogits,
    bool compactLogits,
    Sampler *sampler,
    bool greedy) const {
    int toks[256];
    float probs[256];
    const unsigned int n = getConstrainedProbs(
        logits, nNodes, topKLogits, compactLogits, sampler, greedy, toks, probs, 256u);
    if (n <= 1u || greedy || sampler == nullptr || sampler->getTemp() <= 0.0f)
        return toks[0];
    const float coin = sampler->sampleFloat();
    float cdf = 0.0f;
    for (unsigned int i = 0u; i < n; i++) {
        cdf += probs[i];
        if (coin < cdf) return toks[i];
    }
    return toks[n - 1u];
}
