# revdict

A local, offline reverse-dictionary CLI. Give it a word and it shows the
standard definition; give it a phrase describing a meaning and it suggests
matching words — every result tagged with an emotion/connotation badge.
Runs entirely on-device (WordNet, Wiktionary, and small local ML models),
no API keys, no per-query network calls.

## Requirements

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- [`fzf`](https://github.com/junegunn/fzf) for the optional one-shot picker and legacy live mode

## Install

```bash
uv sync --all-extras
```

This creates `.venv/` and installs everything, including a CPU-only PyTorch
build (no CUDA download, regardless of platform). Symlink the entry point
onto your `PATH` so you can drop the `.venv/bin/` prefix everywhere below:

```bash
ln -sf "$(pwd)/.venv/bin/revdict" ~/.local/bin/revdict
```

## First-time setup

Build the local search index once (downloads WordNet, a Wiktionary extract,
and a few small ML models; takes on the order of 30 minutes depending on
your machine):

```bash
revdict build-index
```

An ordinary rebuild reuses datasets only after verifying their recorded
SHA-256 checksums. To explicitly request fresh upstream snapshots:

```bash
revdict build-index --refresh-data
```

A failed download or validation never replaces the last verified dataset or
the active index.

### Index integrity and reproducibility

New indexes are immutable, versioned bundles under
`~/.cache/rev_dictionary/index/versions/`. A build writes into a narrowly
scoped staging directory, records corpus hashes, source metadata, model
revisions, artifact checksums, schema version, dimensions, row counts, and
coverage statistics in `manifest.json`, and validates every reference before
atomically switching the `index/current` symlink. If validation or publication
fails, the previous index remains current. On daemon startup, schema-v2 and
legacy indexes are upgraded locally under the same build lock before the
socket opens. Status reports this as `optimizing-index`; concurrent launchers
wait for the live owner without a timeout. The upgrade reuses immutable source
artifacts, derives compact schema-v3 arrays, validates exact equivalence, and
atomically switches `current`. It does not download data, regenerate
embeddings, or delete the previous bundle.

Normal search never loads the corpus-wide JSON dictionaries. Metadata records
are decoded only for exact senses, the reranker pool, and displayed results;
headwords, frequencies, filters, and phonetic structures use read-only mapped
schema-v3 artifacts. Missing or invalid compact artifacts fail with an index
optimization error instead of falling back to a full JSON scan.

Downloaded datasets have adjacent `.source.json` provenance files. Existing
files are never treated as valid merely because they exist: their hashes and
validator versions must match. Refreshes use HTTPS, bounded network-operation
timeouts and retries, and separate partial files.

Definition embeddings are stored once per unique definition, with a compact
record-to-vector mapping. This avoids duplicating vectors for many records
that share a gloss while retaining record-level ranking.

### Search latency

The table below is an end-to-end daemon benchmark on the real 787,585-headword,
1,267,250-sense index using an AMD Ryzen 7 7700 (CPU only), `top_n=10` unless
shown otherwise. Times include Unix-socket transport, result enrichment, and
JSON encoding. “First call” is the first timed request for that workload after
restarting the daemon; the remaining rows were measured sequentially in the
same process, and “median” is five subsequent calls. There is no query/result
cache: every request is planned and executed. The persistent
definition-emotion cache described below is still used, so a result containing
previously unseen definitions can additionally pay one batched classifier
inference.

| Workload                                         | Previous scan | First call | Median of 5 |
| ------------------------------------------------ | ------------: | ---------: | ----------: |
| Semantic reverse lookup                          |             — |   489.5 ms |    357.2 ms |
| Semantic + structural (`bl*:snow`)               |             — |   661.4 ms |    502.0 ms |
| Autocomplete, broad prefix (`b`)                 |             — |    14.3 ms |     14.1 ms |
| Autocomplete, prefix (`blu`)                     |             — |     0.3 ms |      0.3 ms |
| Autocomplete, fuzzy (`xqz`)                      |             — |     5.1 ms |      2.4 ms |
| Prefix (`blue*`)                                 |        2.4 ms |     4.5 ms |      3.0 ms |
| Suffix (`*bird`)                                 |      229.3 ms |     7.3 ms |      2.8 ms |
| Mixed wildcard (`bl????rd`)                      |      176.3 ms |     8.8 ms |      6.7 ms |
| Fixed length (`?????`)                           |      433.2 ms |    18.2 ms |     16.6 ms |
| Consonant/vowel pattern (`#@#@`)                 |      211.4 ms |     7.3 ms |      5.5 ms |
| Combined clauses (`?????,*y*`)                   |      220.3 ms |    10.0 ms |      8.5 ms |
| Anagram (`//joyful`)                             |      355.8 ms |     1.1 ms |      0.3 ms |
| Excluded letters (`-abcd`)                       |    1,135.8 ms |    18.2 ms |     17.3 ms |
| Restricted alphabet (`+abcd`)                    |      264.4 ms |     3.4 ms |      1.7 ms |
| Acronym expansion (`expand:nasa`)                |      168.7 ms |     1.2 ms |      0.5 ms |
| Phrase token (`**winter**`)                      |      112.3 ms |     5.9 ms |      3.3 ms |
| Broad prefix + category (`a*`, noun)             |    1,244.1 ms |    20.9 ms |     18.9 ms |
| Broad prefix + syllables (`a*`, 2)               |    1,004.1 ms |    17.8 ms |     14.7 ms |
| Prefix + primary vowel (`blue*`, UW)             |       14.9 ms |     3.7 ms |      2.9 ms |
| Fixed length + rhyme (`??????`, coat)            |             — |    23.4 ms |     21.6 ms |
| Prefix + sounds-like (`c*`, cat)                 |             — |    17.5 ms |     12.5 ms |
| Prefix + meter (`blue*`, `/`)                    |       15.3 ms |     5.4 ms |      4.3 ms |
| Combined category + syllables (`a*`, noun, 2)    |             — |    15.9 ms |     14.2 ms |
| Suffix + alphabetical sort (`*bird`, `top_n=30`) |             — |    17.1 ms |     14.2 ms |

Semantic searches still exhaustively score the complete float32 embedding
matrix and rerank at least 600 candidates. Structural planning changes only
how an exact eligible scope is found; it does not reduce the semantic pool or
approximate any filter.

Autocomplete is not debounced. Its frequency-ranked prefix lookup reads the
headword-aligned compact frequency array directly, and the daemon services it
independently of the serialized semantic-search worker. Full result searches
retain their 200 ms typing debounce.

### Emotion tagging

Emotion badges use a revision-pinned, sense-definition classifier with NRC
EmoLex and SentiWordNet retained as separate evidence. NRC is treated as a
word-level prior rather than displayed as competing sense labels. Classifier
predictions must pass confidence, top-label margin, entropy, definition-domain,
and independent-evidence checks; otherwise the badge honestly becomes
`neutral`, `mixed`, or `unknown`. This prevents emotionally irrelevant senses
from receiving confident-looking tags and prevents contradictory category and
polarity combinations. All eight NRC categories remain available, including
`trust` and `anticipation`, while multi-emotion priors are not reduced by
alphabetically picking one label.

Classifier predictions are batched and cached by model revision plus exact
definition in `~/.cache/rev_dictionary/emotion-predictions-v1.sqlite3`. A
damaged prediction cache is moved aside with a `.corrupt-*` suffix and rebuilt;
it is not silently deleted.

## Usage

```bash
# Native live terminal UI — query syntax, sort/category controls, phonetic
# filters, results, and preview remain on screen together
revdict

# One-shot fzf picker — Enter prints the selected word
revdict "happy"
revdict "feeling of intense annoyance"

# One-shot, plain-text output (no fzf) — good for scripting
revdict "happy" --no-interactive

# Show more/fewer candidates (default 30)
revdict "happy" --no-interactive -n 10

# Optional legacy fzf live session
revdict --fzf
```

### Native live UI

Bare `revdict` opens the native terminal UI. Type ordinary reverse-dictionary
queries or any form from the [query syntax](#query-syntax) table. It shows up
to 50 results, with the list, filters, preview, and a one-line live search
progress status that disappears when idle. It shows the completed percentage, current phase, phase
number, and live details such as the model or index currently loading. `F2` opens every supported filter:
Sort and Category are arrow-key/mouse radio lists, while phonetic filters are
validated text fields. `F1` is generated from those control definitions and
the keybinding registry, so it always reflects the UI.

The UI uses your terminal's ANSI palette rather than a bundled theme. Chrome
(section rules, titles, part-of-speech tags, and scrollbars) stays in the
terminal's default foreground, using only bold or dim attributes. Colour is
reserved for headwords, positive/negative sentiment, match confidence, and the
focused footer action. Headwords default to green; set `REVDICT_ACCENT` to
`green`, `yellow`, or `magenta` to choose another terminal-palette accent. It automatically uses 24-bit output only when
`COLORTERM` advertises `truecolor` or `24bit`; `revdict --truecolor` makes the
same explicit request but never overrides a terminal that does not advertise
support. `NO_COLOR` disables every colour, including stress, while preserving
readability attributes. Stress marks otherwise retain a fixed gold accent that
does not depend on a terminal theme's yellow slot. Selection reverses only the
terminal's own foreground/background across every wrapped result line. Results
use fixed headword and part-of-speech columns, with definitions aligned at a
stable hanging indent. Results and previews have proportional, arrow-free
scrollbars: mouse-wheel scrolling works in either pane, and words wrap only at
word boundaries. Footer actions use bracketed key codes such as `[F1] Help`, so
they remain visibly interactive even when colours are disabled.

| Key                 | Action                                                          |
| ------------------- | --------------------------------------------------------------- |
| `F1`                | Toggle generated query, filter, and keybinding help             |
| `F2`                | Open/close search controls (`↑` / `↓` choose Sort and Category) |
| `F3`                | Toggle the preview pane                                         |
| `F4`                | Toggle writing chat; Enter sends while its input has focus      |
| `F5`                | Open/save the active chat provider’s local settings             |
| `Ctrl-J`            | In Chat, insert a newline without sending                       |
| `Ctrl-Z`            | In Chat, undo the latest turn and restore its message           |
| `Ctrl-Y`            | In Chat, retry the latest response                              |
| `Ctrl-S`            | Switch suggestions between spelling and sound                   |
| `Ctrl-R`            | Cycle sort order                                                |
| `Ctrl-N` / `Ctrl-P` | Select next/previous result                                     |
| `Enter`             | Copy the selected headword                                      |
| `Ctrl-O`            | Copy and open the selected result's OneLook link                |
| `Esc`               | Clear the query; press again on an empty query to quit          |
| `Ctrl-C`            | Quit immediately                                                |

When you only know how a word sounds, spell it by ear and press `Ctrl-S` (or
click the button beside the query): `rondayvoo` offers *rendezvous* and
`sikology` offers *psychology*. The prompt reads `sound>` while sound
suggestions are active; picking one, clearing the query, or pressing `Ctrl-S`
again returns to the normal suggestions, which are unaffected. Phrases and
words without a stored pronunciation cannot be found this way.

The preview ends with a terminal-native OneLook link for the selected result.
Hold Ctrl and click the URL to open that result in your browser.
In a local session, `Ctrl-O` also opens the browser after copying the URL.
Over SSH it copies through OSC 52 without trying to launch a browser on the
remote host; use the OSC 8 preview link to open it on the client machine.

Help, filters, writing chat, and chat setup are exclusive views: selecting a
different function key closes the previous view and moves focus to the new
one. Press the active view's key again, or press `Esc`, to return to results.

The native live UI does not require fzf. `revdict --fzf` retains the earlier
fzf session for users who prefer it; one-shot interactive queries continue to
use fzf when it is installed.

### Writing chat

`F4` opens the writing-assistant pane. It pre-fills a request using the active
search query plus the highlighted word and definition; press `Enter` to send
it, then continue the conversation in the same pane. User messages are compact
and right-aligned; assistant messages are compact and left-aligned. `Ctrl-Z`
undoes the latest turn and restores its message to the composer, while
`Ctrl-Y` retries its response without duplicating provider history. Provider
failures appear in a modal with Retry and Dismiss actions. `F5` opens editable
provider settings and saves them locally.

Configure a provider before first use. This stores endpoints, model choices,
and any supplied API key in `~/.config/revdict/chat.json` with `0600`
permissions; no credential is ever stored in the repository. `--test` makes a
single inexpensive models request and never asks a model to generate text:

```bash
# OpenAI-compatible servers, including Ollama-compatible endpoints.
revdict chat-config --provider ollama --endpoint http://localhost:11434 --model my-model --test

# Gemini: --test also discovers and saves compatible text-chat models.
revdict chat-config --provider gemini --api-key "$REVDICT_GEMINI_API_KEY" --model gemini-3.6-flash --test

# OpenAI and Anthropic use their ordinary default endpoints; endpoints remain editable.
revdict chat-config --provider openai --model gpt-4.1-mini --api-key "$OPENAI_API_KEY" --test
revdict chat-config --provider anthropic --model claude-sonnet-4-5 --api-key "$ANTHROPIC_API_KEY" --test
```

The F4 chat is one global conversation by default. Start `revdict --chat-per-word` to keep a separate chat for each dictionary sense and restore it when you return to that result.

An API key can instead be supplied by the provider-specific environment
variable shown above. The key is optional for OpenAI-compatible endpoints (`OPENAI_API_KEY`) and Ollama (`REVDICT_OLLAMA_API_KEY`); when omitted, no `Authorization` header is sent.
The provider test only lists models, so it does not load or spam a slow local
generation model.

The first query when no daemon is running starts a background daemon that keeps the index
and models warm in memory, so subsequent queries are fast. The native UI uses
the daemon's progress protocol; if it finds an older daemon, it restarts it
once automatically before replaying the current query. This keeps exactly one
daemon running while enabling truthful progress details. Startup has no fixed
timeout: concurrent clients wait on the same process while it loads, and only
retry after that process actually exits.

```bash
revdict daemon status   # is it running?
revdict daemon stop     # stop it (e.g. before rebuilding the index)
```

### HTTP search API

The same daemon also serves `GET /v1/query` on `0.0.0.0:8787` by default.
The `q` parameter accepts everything supported by the search bar: ordinary
words and reverse-dictionary descriptions as well as wildcard, anagram,
letter-set, acronym-expansion, phrase-token, and combined queries. Exact
headword lookups return the first indexed sense; every other mode returns ten
candidates by default.

```bash
# Exact dictionary lookup
curl --get 'http://127.0.0.1:8787/v1/query' \
  --data-urlencode 'q=telescope'

# Reverse lookup with a result-count override
curl --get 'http://127.0.0.1:8787/v1/query' \
  --data-urlencode 'q=an instrument for viewing distant objects' \
  --data-urlencode 'limit=20'

# Search syntax and filters use the same engine as the terminal UI
curl --get 'http://127.0.0.1:8787/v1/query' \
  --data-urlencode 'q=bl*:snow' \
  --data-urlencode 'category=noun' \
  --data-urlencode 'syllables=2' \
  --data-urlencode 'sort=most_common'
```

For a complete shell client that sends highlighted text to the API and shows
the results in a desktop notification, see
[`define.sh`](https://github.com/nijuyonkadesu/dotfiles/blob/master/bin/define.sh).

`limit` accepts 1 through 100. The optional filters are `sort`, `category`,
`syllables`, `primary_vowel`, `rhymes_with`, `sounds_like`, and `meter`; their
values are identical to the corresponding CLI/search-bar controls. Responses
are UTF-8 JSON with a stable `api_version`, the original and resolved query,
the lookup `mode`, result count, correction information, and normalized result
records. Request failures use an `error` object and an appropriate 4xx or 5xx
HTTP status.

For a misspelled plain word, the API conservatively checks nearby indexed
headwords. A unique close match is searched automatically and reported through
`resolved_query` and `correction`; an ambiguous match leaves the original
reverse search untouched and reports up to three suggestions instead. Indexed
words, queries shorter than four letters, multiword text, and every search
syntax form are never rewritten.

Set `REVDICT_HTTP_HOST` and `REVDICT_HTTP_PORT` in the daemon's environment to
change the listener, stopping the existing daemon before restarting it. The
HTTP listener has no authentication or TLS. Binding to the default `0.0.0.0`
makes it available to hosts that can reach this machine, so use a firewall or
bind it to `127.0.0.1` on an untrusted network.

If you rebuild the index while a daemon is running, it keeps serving the old
data until you stop it — `build-index` will remind you if this applies.

Daemon startup messages and request errors are written to
`~/.cache/rev_dictionary/daemon.log`; tail it to troubleshoot a daemon
that won't start or keeps crashing. Status distinguishes `starting`,
`optimizing-index`, and a `ready` process whose socket has become `unhealthy`.

## Clipboard copy on Enter

In the native live UI, pressing Enter on a highlighted candidate copies it to
your clipboard. The legacy fzf live session does the same. Over SSH and/or
inside tmux, this goes through the terminal's OSC 52 escape sequence —
reaching the clipboard of the device you're physically using, not the remote
host's own clipboard — provided your terminal emulator and tmux's
`set-clipboard` support it. Otherwise it falls back to whichever of `wl-copy`,
`xclip`, `xsel`, or `pbcopy` is available locally.

## Optional: stress-marked pronunciation

If you also have the [`emphasis`/`stressmark`](https://github.com/nijuyonkadesu/emphasis)
project cloned locally, installing it into revdict's own venv adds a
"Stress" column/line to results (e.g. `HAPpy`) showing primary/secondary
syllable stress:

```bash
uv pip install -e /path/to/emphasis
```

This is a fully optional plugin — `stressmark` is never a declared
dependency of `revdict`, so nothing changes for anyone who doesn't install
it. Since the daemon loads it once at startup, run `revdict daemon stop`
after installing or uninstalling it so the next query picks up the change.

## Query syntax

Beyond plain word lookups and free-text meaning search, `revdict` understands
a small pattern-matching DSL, typed directly into the same prompt (works in
both the live session and one-shot `revdict "..."` queries):

| Query                      | Matches                                                                                                                                                                             |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bluebird`                 | Exact word lookup / free-text meaning search (unchanged default)                                                                                                                    |
| `blue*`                    | Words starting with "blue"                                                                                                                                                          |
| `*bird`                    | Words ending with "bird"                                                                                                                                                            |
| `bl????rd`                 | Starts with "bl", ends with "rd", 4 letters between                                                                                                                                 |
| `?????`                    | Any 5-letter word                                                                                                                                                                   |
| `*y*`                      | Words containing "y" anywhere                                                                                                                                                       |
| `?????,*y*`                | Combine clauses with a comma (AND): 5 letters AND contains "y"                                                                                                                      |
| `//fuljyo` or `//fuljyo//` | Anagram/unscramble: words using exactly these letters                                                                                                                               |
| `-abcd`                    | Words that don't contain any of these letters (one-shot CLI use needs `revdict -- -abcd` — the leading `-` otherwise looks like a flag to argparse; unaffected in the live session) |
| `+abcd`                    | Words built only from these letters                                                                                                                                                 |
| `bl*:snow`                 | Starts with "bl" AND related in meaning to "snow"                                                                                                                                   |
| `:snow`                    | Meaning search, explicit form (same as typing `snow` directly)                                                                                                                      |
| `**winter**`               | Multi-word phrases containing the whole word "winter"                                                                                                                               |
| `expand:nasa`              | Phrases whose initials spell "nasa"                                                                                                                                                 |

Note: `*`, `?`, `#`, `@`, `//` (anywhere in the string), and a leading
`+`/`-` are pattern-syntax triggers, so a free-text meaning query
containing one of those (e.g. "a word for asking a question?") will be
parsed as a pattern instead. A `:` anywhere in a meaning query has the
same effect -- it splits the query into a pattern part (before the colon)
and a meaning part (after), so e.g. "note: a written record" is parsed as
a pattern search for the literal word "note" combined with a meaning
search for "a written record," not a single meaning query. Prefix the
query with `:` (with nothing before it) to force plain meaning search
explicitly.

## Sort order

By default, results are ordered by relevance ("most similar" to your
query). Override this with `--sort`:

| `--sort` value        | Order                                                                         |
| --------------------- | ----------------------------------------------------------------------------- |
| `relevance` (default) | Most similar first (semantic match quality)                                   |
| `alpha`               | A → Z                                                                         |
| `alpha_desc`          | Z → A                                                                         |
| `shortest`            | Shortest word first                                                           |
| `longest`             | Longest word first                                                            |
| `most_common`         | Most common in the 2010–2019 English Fiction corpus first                     |
| `least_common`        | Least common in the 2010–2019 English Fiction corpus first                    |
| `most_formal`         | Most formal-register first (e.g. "lavatory" before "toilet" before "khazi")   |
| `oldest`              | Most archaic/dated/obsolete/historical-tagged first                           |
| `most_modern`         | Least archaic/dated/obsolete/historical-tagged first                          |
| `most_lyrical`        | Smoothest-sounding (fewest/shortest consonant clusters) first -- experimental |

```bash
revdict "happy" --sort alpha --no-interactive
revdict "blue*" --sort longest --no-interactive
revdict "toilet" --sort most_formal --no-interactive
```

`most_common`/`least_common` reuse the same literary-frequency data that
already nudges the default relevance ranking — a word with no frequency
data at all (very rare hyphenated/multi-word entries) sorts as if it had
zero frequency.

`most_formal`/`oldest`/`most_modern` reuse the same Wiktionary register
tags `--category old`/`--category idiom_slang` are built on (see below) —
they need the same reindex those categories need on an older index.
`most_formal` ranks by the formal ↔ informal spectrum only, not by
subject-matter domain — a legal term like "writ" is not specifically
detected as legal, only as (in this case) untagged/neutral register; true
topic/domain detection (e.g. distinguishing legal terms specifically) is
not yet implemented. These three sorts rank by whichever single sense of
a word actually matched your query, not by whether the word has _any_
tagged sense anywhere — a word like "glad" can have separate obsolete and
informal senses in Wiktionary, but if your query matches its plain,
untagged sense, it sorts as neutral/formal-tied rather than as old or
informal. Untagged/tied candidates keep their original relevance order
rather than moving to an arbitrary position.

`most_lyrical` is an experimental approximation of "smooth/euphonious
sounding" based on average consonant-cluster length in the word's
pronunciation — it needs the same `revdict build-index` reindex
`--syllables`/`--meter`/etc. need (see "Phonetic filters" below), and
words without precomputed phonetics data (multi-word/hyphenated
headwords, or an un-reindexed older index) sort last rather than being
excluded.

## Category filter

Results default to matching any part of speech or register. Narrow them with `--category`:

| `--category` value | Matches                                                 |
| ------------------ | ------------------------------------------------------- |
| `all` (default)    | Everything                                              |
| `noun`             | Nouns only                                              |
| `adjective`        | Adjectives only                                         |
| `verb`             | Verbs only                                              |
| `adverb`           | Adverbs only                                            |
| `idiom_slang`      | Idiomatic phrases, slang, vulgar, and colloquial senses |
| `old`              | Archaic, dated, obsolete, and historical senses         |

```bash
revdict "feeling of intense annoyance" --category adjective --no-interactive
```

`noun`/`adjective`/`verb`/`adverb`/`all` work with any existing index. `old` relies entirely on Wiktionary's register tags, which are only captured starting with this version — it comes back empty on an older index (not error) until you run `revdict build-index` to rebuild. `idiom_slang` also uses those tags, but additionally matches on part of speech (`phrase`/`proverb`), a field that's always been in the metadata — so it already returns those pos-based matches on an old index, and simply gains the extra slang/idiomatic/vulgar/colloquial tag-based matches once you reindex.

## Phonetic filters

Five filters based on pronunciation, computed from a `revdict build-index` reindex (see below) — combine any of them, and combine them with `--category`/`--sort` too:

| Flag                    | Matches                                                                                                                                                                                                                                                     |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--syllables N`         | Headwords with exactly N syllables                                                                                                                                                                                                                          |
| `--primary-vowel VOWEL` | Headwords whose stressed syllable's vowel is VOWEL (an ARPAbet vowel symbol — AA, AE, AH, AO, AW, AY, EH, ER, EY, IH, IY, OW, OY, UH, UW)                                                                                                                   |
| `--rhymes-with WORD`    | Headwords that rhyme with WORD                                                                                                                                                                                                                              |
| `--sounds-like WORD`    | Headwords that are phonetically close to WORD (not just spelled similarly)                                                                                                                                                                                  |
| `--meter PATTERN`       | Headwords whose stressed/unstressed syllable pattern matches PATTERN — a string of `/` (stressed) and `x` (unstressed), one character per syllable, e.g. `/x` (trochee, like "happy"), `x/` (iamb, like "record" the verb), `/xx` (dactyl, like "elephant") |

```bash
revdict "feeling of intense annoyance" --syllables 2 --no-interactive
revdict "small carnivore" --rhymes-with hat --no-interactive
```

**Requires a reindex.** Unlike category filtering, none of these five work at all on an index built before this feature shipped — run `revdict build-index` to rebuild. Phonetic data is only computed for single-word headwords with no internal hyphen (multi-word phrases and hyphenated compounds are skipped — the underlying `stressmark` library doesn't reliably syllabify either yet); those headwords simply never match any phonetic filter, on any index.

`--rhymes-with`/`--sounds-like` additionally need the `stressmark` library installed and importable at query time (not just at index-build time) — they resolve your target word's pronunciation live, since it's not something a reindex could have precomputed. If `stressmark` isn't installed, these two flags fail with a clear error rather than silently returning no results.

`--rhymes-with`/`--sounds-like` resolve their target word's pronunciation as a **noun** by default, since the CLI doesn't collect a part of speech for the target word — this matters for a heteronym like "record" (`--rhymes-with record` uses the noun pronunciation "REH-kerd", not the verb "ri-KORD"), which can produce a different rhyme key than you might expect.

Rhyme/sounds-like matches for obscure words not in the CMU Pronouncing Dictionary rely on a machine-predicted (G2P) pronunciation, which isn't always linguistically correct — so an occasional odd match (e.g. a rare compound word matching a target it doesn't actually rhyme with) is expected, not necessarily a bug.

---

onelook.com has been a big inspiration for me. Thank you!! ~(kinda rude for the llm not not mention the wonderful site anywhere... I had to add it)~
