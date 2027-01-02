const std = @import("std");
const Io = std.Io;

pub fn writeZsh(w: *Io.Writer) !void {
    try w.writeAll(
        \\#compdef jrip
        \\
        \\_jrip() {
        \\  local -a subcommands engines quotes colors shells
        \\  subcommands=(
        \\    'count:Count newlines and pattern matches across files or stdin'
        \\    'extract:Extract JSON fields by dotted path using structural indexing'
        \\    'completions:Generate shell completion scripts (zsh, bash, fish)'
        \\    'info:Show hardware, page size, NEON, and Metal GPU capabilities'
        \\    'bench:Run self-verified throughput benchmarks across engines'
        \\    'gen:Generate a synthetic skewed-line-length JSONL corpus'
        \\  )
        \\  engines=(auto scalar simd neon neon-mt metal)
        \\  quotes=(any inside outside)
        \\  colors=(auto always never)
        \\  shells=(zsh bash fish)
        \\
        \\  if (( CURRENT == 2 )); then
        \\    _describe -t subcommands 'subcommand' subcommands
        \\    _arguments -S \
        \\      '(-e --pattern)'{-e,--pattern}'[Pattern to match (repeatable)]:pattern:' \
        \\      '--in-strings[Match only inside JSON string literals]' \
        \\      '--outside-strings[Match only outside JSON string literals]' \
        \\      '--quote[Quote filter mode]:mode:(any inside outside)' \
        \\      '(-c --count)'{-c,--count}'[Print counts only]' \
        \\      '(-o --offsets)'{-o,--offsets}'[Print match byte offsets]' \
        \\      '(-m --max-count)'{-m,--max-count}'[Stop after N lines/hits (0 = unlimited)]:count:' \
        \\      '--color[Colorize matching output]:when:(auto always never)' \
        \\      '(-H --with-filename)'{-H,--with-filename}'[Always prefix lines with filename]' \
        \\      '--no-filename[Never prefix lines with filename]' \
        \\      '--stats[Print throughput summary to stderr]' \
        \\      '(-E --engine)'{-E,--engine}'[Execution engine]:engine:(auto scalar simd neon neon-mt metal)' \
        \\      '--gpu-threshold[Auto CPU/GPU crossover threshold in bytes]:bytes:' \
        \\      '--cold[Request cold-mapping reads]' \
        \\      '(-V --version)'{-V,--version}'[Print version]' \
        \\      '(-h --help)'{-h,--help}'[Print help]' \
        \\      '*:file:_files'
        \\    return
        \\  fi
        \\
        \\  case "${words[2]}" in
        \\    count)
        \\      _arguments -S \
        \\        '(-e --pattern)'{-e,--pattern}'[Pattern to count (repeatable)]:pattern:' \
        \\        '--in-strings[Match only inside JSON string literals]' \
        \\        '--outside-strings[Match only outside JSON string literals]' \
        \\        '--quote[Quote filter mode]:mode:(any inside outside)' \
        \\        '--batch[Pack small files into a 16 KiB-aligned BatchArena]' \
        \\        '(-E --engine)'{-E,--engine}'[Execution engine]:engine:(auto scalar simd neon neon-mt metal)' \
        \\        '--gpu-threshold[Auto CPU/GPU crossover threshold in bytes]:bytes:' \
        \\        '--cold[Request cold-mapping reads]' \
        \\        '(-h --help)'{-h,--help}'[Print help]' \
        \\        '*:file:_files'
        \\      ;;
        \\    extract)
        \\      _arguments -S \
        \\        '(-f --field)'{-f,--field}'[Dotted field path to extract (repeatable)]:path:' \
        \\        '(-u --unescape)'{-u,--unescape}'[Decode JSON escape sequences in string values]' \
        \\        '--json[Emit extracted fields as compact JSON objects]' \
        \\        '(-m --max-count)'{-m,--max-count}'[Stop after N matching records]:count:' \
        \\        '--stats[Print throughput summary to stderr]' \
        \\        '(-E --engine)'{-E,--engine}'[Execution engine]:engine:(auto scalar neon neon-mt)' \
        \\        '--cold[Request cold-mapping reads]' \
        \\        '(-h --help)'{-h,--help}'[Print help]' \
        \\        '*:file:_files'
        \\      ;;
        \\    completions)
        \\      _arguments -S \
        \\        '(-h --help)'{-h,--help}'[Print help]' \
        \\        '1:shell:(zsh bash fish)'
        \\      ;;
        \\    info)
        \\      _arguments -S '(-h --help)'{-h,--help}'[Print help]'
        \\      ;;
        \\    bench)
        \\      _arguments -S \
        \\        '(-e --pattern)'{-e,--pattern}'[Single pattern to match]:pattern:' \
        \\        '--patterns[Comma-separated multi-pattern list]:patterns:' \
        \\        '--in-strings[Match only inside JSON string literals]' \
        \\        '--outside-strings[Match only outside JSON string literals]' \
        \\        '--quote[Quote filter mode]:mode:(any inside outside)' \
        \\        '--index[Benchmark structural JSONL indexer]' \
        \\        '--scalars[Include non-string scalar starts (with --index)]' \
        \\        '--iters[Measured iterations per engine]:iters:' \
        \\        '--warmup[Warmup runs for hot mode]:warmup:' \
        \\        '--cold[Request cold-mapping reads]' \
        \\        '--collect-newlines[Also collect newline/structural offsets]' \
        \\        '--markdown[Output Markdown table]' \
        \\        '(-h --help)'{-h,--help}'[Print help]' \
        \\        '*:file:_files'
        \\      ;;
        \\    gen)
        \\      _arguments -S \
        \\        '--out[Output JSONL file path]:path:_files' \
        \\        '--size-mb[Target file size in MiB]:size:' \
        \\        '(-h --help)'{-h,--help}'[Print help]'
        \\      ;;
        \\    *)
        \\      _arguments -S \
        \\        '(-e --pattern)'{-e,--pattern}'[Pattern to match (repeatable)]:pattern:' \
        \\        '--in-strings[Match only inside JSON string literals]' \
        \\        '--outside-strings[Match only outside JSON string literals]' \
        \\        '--quote[Quote filter mode]:mode:(any inside outside)' \
        \\        '(-c --count)'{-c,--count}'[Print counts only]' \
        \\        '(-o --offsets)'{-o,--offsets}'[Print match byte offsets]' \
        \\        '(-m --max-count)'{-m,--max-count}'[Stop after N lines/hits (0 = unlimited)]:count:' \
        \\        '--color[Colorize matching output]:when:(auto always never)' \
        \\        '(-H --with-filename)'{-H,--with-filename}'[Always prefix lines with filename]' \
        \\        '--no-filename[Never prefix lines with filename]' \
        \\        '--stats[Print throughput summary to stderr]' \
        \\        '(-E --engine)'{-E,--engine}'[Execution engine]:engine:(auto scalar simd neon neon-mt metal)' \
        \\        '--gpu-threshold[Auto CPU/GPU crossover threshold in bytes]:bytes:' \
        \\        '--cold[Request cold-mapping reads]' \
        \\        '(-V --version)'{-V,--version}'[Print version]' \
        \\        '(-h --help)'{-h,--help}'[Print help]' \
        \\        '*:file:_files'
        \\      ;;
        \\  esac
        \\}
        \\
        \\_jrip "$@"
        \\
    );
}

pub fn writeBash(w: *Io.Writer) !void {
    try w.writeAll(
        \\_jrip_completions() {
        \\  local cur prev cmd
        \\  cur="${COMP_WORDS[COMP_CWORD]}"
        \\  prev="${COMP_WORDS[COMP_CWORD-1]}"
        \\  cmd="${COMP_WORDS[1]:-}"
        \\
        \\  case "$prev" in
        \\    -E|--engine)
        \\      if [[ "$cmd" == "extract" ]]; then
        \\        COMPREPLY=( $(compgen -W "auto scalar neon neon-mt" -- "$cur") )
        \\      else
        \\        COMPREPLY=( $(compgen -W "auto scalar simd neon neon-mt metal" -- "$cur") )
        \\      fi
        \\      return
        \\      ;;
        \\    --quote)
        \\      COMPREPLY=( $(compgen -W "any inside outside" -- "$cur") )
        \\      return
        \\      ;;
        \\    --color)
        \\      COMPREPLY=( $(compgen -W "auto always never" -- "$cur") )
        \\      return
        \\      ;;
        \\    completions)
        \\      COMPREPLY=( $(compgen -W "zsh bash fish" -- "$cur") )
        \\      return
        \\      ;;
        \\    --out)
        \\      COMPREPLY=( $(compgen -f -- "$cur") )
        \\      return
        \\      ;;
        \\  esac
        \\
        \\  if [[ "$COMP_CWORD" -eq 1 && "$cur" != -* ]]; then
        \\    COMPREPLY=( $(compgen -W "count extract completions info bench gen" -- "$cur") )
        \\    return
        \\  fi
        \\
        \\  if [[ "$cur" == -* ]]; then
        \\    local opts=""
        \\    case "$cmd" in
        \\      count)
        \\        opts="-e --pattern --in-strings --outside-strings --quote --batch -E --engine --gpu-threshold --cold -h --help"
        \\        ;;
        \\      extract)
        \\        opts="-f --field -u --unescape --json -m --max-count --stats -E --engine --cold -h --help"
        \\        ;;
        \\      completions)
        \\        opts="-h --help"
        \\        ;;
        \\      info)
        \\        opts="-h --help"
        \\        ;;
        \\      bench)
        \\        opts="-e --pattern --patterns --in-strings --outside-strings --quote --index --scalars --iters --warmup --cold --collect-newlines --markdown -h --help"
        \\        ;;
        \\      gen)
        \\        opts="--out --size-mb -h --help"
        \\        ;;
        \\      *)
        \\        opts="-e --pattern --in-strings --outside-strings --quote -c --count -o --offsets -m --max-count --color -H --with-filename --no-filename --stats -E --engine --gpu-threshold --cold -h --help -V --version"
        \\        ;;
        \\    esac
        \\    COMPREPLY=( $(compgen -W "$opts" -- "$cur") )
        \\    return
        \\  fi
        \\
        \\  COMPREPLY=( $(compgen -f -- "$cur") )
        \\}
        \\
        \\complete -F _jrip_completions jrip
        \\
    );
}

pub fn writeFish(w: *Io.Writer) !void {
    try w.writeAll(
        \\complete -c jrip -f -n '__fish_use_subcommand' -a count -d 'Count newlines and pattern matches'
        \\complete -c jrip -f -n '__fish_use_subcommand' -a extract -d 'Extract JSON fields by dotted path'
        \\complete -c jrip -f -n '__fish_use_subcommand' -a completions -d 'Generate shell completion script'
        \\complete -c jrip -f -n '__fish_use_subcommand' -a info -d 'Show hardware and GPU capabilities'
        \\complete -c jrip -f -n '__fish_use_subcommand' -a bench -d 'Run self-verified engine benchmarks'
        \\complete -c jrip -f -n '__fish_use_subcommand' -a gen -d 'Generate synthetic JSONL corpus'
        \\
        \\# Default search options
        \\complete -c jrip -n '__fish_use_subcommand' -s e -l pattern -d 'Pattern to match (repeatable)'
        \\complete -c jrip -n '__fish_use_subcommand' -l in-strings -d 'Match only inside JSON string literals'
        \\complete -c jrip -n '__fish_use_subcommand' -l outside-strings -d 'Match only outside JSON string literals'
        \\complete -c jrip -n '__fish_use_subcommand' -l quote -xa 'any inside outside' -d 'Quote filter mode'
        \\complete -c jrip -n '__fish_use_subcommand' -s c -l count -d 'Print counts only'
        \\complete -c jrip -n '__fish_use_subcommand' -s o -l offsets -d 'Print match byte offsets'
        \\complete -c jrip -n '__fish_use_subcommand' -s m -l max-count -d 'Max printed lines/hits'
        \\complete -c jrip -n '__fish_use_subcommand' -l color -xa 'auto always never' -d 'Colorize matching output'
        \\complete -c jrip -n '__fish_use_subcommand' -s H -l with-filename -d 'Always prefix with filename'
        \\complete -c jrip -n '__fish_use_subcommand' -l no-filename -d 'Never prefix with filename'
        \\complete -c jrip -n '__fish_use_subcommand' -l stats -d 'Print throughput summary to stderr'
        \\complete -c jrip -n '__fish_use_subcommand' -s E -l engine -xa 'auto scalar simd neon neon-mt metal' -d 'Execution engine'
        \\complete -c jrip -n '__fish_use_subcommand' -l gpu-threshold -d 'Auto CPU/GPU threshold in bytes'
        \\complete -c jrip -n '__fish_use_subcommand' -l cold -d 'Request cold-mapping reads'
        \\complete -c jrip -n '__fish_use_subcommand' -s V -l version -d 'Print version'
        \\complete -c jrip -n '__fish_use_subcommand' -s h -l help -d 'Print help'
        \\
        \\# count
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -s e -l pattern -d 'Pattern to count (repeatable)'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -l in-strings -d 'Match only inside JSON string literals'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -l outside-strings -d 'Match only outside JSON string literals'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -l quote -xa 'any inside outside' -d 'Quote filter mode'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -l batch -d 'Pack small files into BatchArena'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -s E -l engine -xa 'auto scalar simd neon neon-mt metal' -d 'Execution engine'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -l gpu-threshold -d 'Auto CPU/GPU threshold in bytes'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -l cold -d 'Request cold-mapping reads'
        \\complete -c jrip -n '__fish_seen_subcommand_from count' -s h -l help -d 'Print help'
        \\
        \\# extract
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -s f -l field -d 'Dotted field path (repeatable)'
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -s u -l unescape -d 'Decode JSON escape sequences'
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -l json -d 'Output compact JSON objects'
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -s m -l max-count -d 'Max matching records'
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -l stats -d 'Print throughput summary to stderr'
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -s E -l engine -xa 'auto scalar neon neon-mt' -d 'Execution engine'
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -l cold -d 'Request cold-mapping reads'
        \\complete -c jrip -n '__fish_seen_subcommand_from extract' -s h -l help -d 'Print help'
        \\
        \\# completions
        \\complete -c jrip -f -n '__fish_seen_subcommand_from completions' -a 'zsh bash fish' -d 'Target shell'
        \\complete -c jrip -f -n '__fish_seen_subcommand_from completions' -s h -l help -d 'Print help'
        \\
        \\# bench
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -s e -l pattern -d 'Single pattern to match'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l patterns -d 'Comma-separated multi-pattern list'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l in-strings -d 'Match only inside JSON string literals'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l outside-strings -d 'Match only outside JSON string literals'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l quote -xa 'any inside outside' -d 'Quote filter mode'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l index -d 'Benchmark structural JSONL indexer'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l scalars -d 'Include non-string scalar starts'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l iters -d 'Measured iterations per engine'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l warmup -d 'Warmup runs for hot mode'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l cold -d 'Request cold-mapping reads'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l collect-newlines -d 'Collect newline/structural offsets'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -l markdown -d 'Output Markdown table'
        \\complete -c jrip -n '__fish_seen_subcommand_from bench' -s h -l help -d 'Print help'
        \\
        \\# gen
        \\complete -c jrip -n '__fish_seen_subcommand_from gen' -l out -rF -d 'Output JSONL file path'
        \\complete -c jrip -n '__fish_seen_subcommand_from gen' -l size-mb -d 'Target file size in MiB'
        \\complete -c jrip -n '__fish_seen_subcommand_from gen' -s h -l help -d 'Print help'
        \\
        \\# info
        \\complete -c jrip -f -n '__fish_seen_subcommand_from info' -s h -l help -d 'Print help'
        \\
    );
}
