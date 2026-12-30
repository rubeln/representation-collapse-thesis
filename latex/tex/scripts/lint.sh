#!/usr/bin/env bash
#
# Lints the .tex sources of the thesis against the rules in "rules.json".
#
# Usage: scripts/lint.sh [file ...]
#
# Without arguments, all .tex files below the /tex directory are checked
# (except for the paths in DEFAULT_IGNORES below). The script can be started
# from any working directory.
#
# Rule format (see rules.json):
#   title        name of the rule (required)
#   rule         extended regular expression (required)
#   args         additional arguments for grep (optional)
#   excludes     list of path fragments that are removed from the checked files;
#                "*" removes all files (optional)
#   includes     list of file name globs (e.g. "chapter[0-9].tex") that are
#                added back after the excludes were applied (optional)
#   mustContain  if true, every file has to match the regex, otherwise no
#                file may match it (optional, default false)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)" # the /tex directory
RULES_FILE="$BASE_DIR/rules.json"
EXIT_CODE=0

# Path fragments which are skipped when no files are passed explicitly:
# generated figures and tables are not written by hand.
DEFAULT_IGNORES=("./img/")

if ! command -v jq >/dev/null 2>&1; then
  echo "Error: 'jq' is required but not installed." >&2
  exit 2
fi

# Resolve files given on the command line relative to the caller's working
# directory *before* changing into the /tex directory.
GIVEN_FILES=()
for arg in "$@"; do
  if ! relative=$(realpath --relative-to="$BASE_DIR" "$arg" 2>/dev/null); then
    echo "Error: file not found: $arg" >&2
    exit 2
  fi
  GIVEN_FILES+=("./$relative")
done

# All paths below (and in rules.json) are relative to the /tex directory.
cd "$BASE_DIR" || exit 2

# All candidate files: either the given ones or every .tex file in /tex
# (excluding /build and /.git).
if [ "${#GIVEN_FILES[@]}" -gt 0 ]; then
  ALL_FILES=("${GIVEN_FILES[@]}")
else
  mapfile -t ALL_FILES < <(
    find . \
      -type f \
      -name "*.tex" \
      ! -path "./build/*" \
      ! -path "./.git/*" |
      sort
  )
fi

# Files checked by default, i.e. before the rule specific excludes/includes.
BASE_FILES=()
for file in "${ALL_FILES[@]}"; do
  skip=false
  if [ "${#GIVEN_FILES[@]}" -eq 0 ]; then
    for ignore in "${DEFAULT_IGNORES[@]}"; do
      if [[ "$file" == *"$ignore"* ]]; then
        skip=true
        break
      fi
    done
  fi
  if [[ "$skip" == false ]]; then
    BASE_FILES+=("$file")
  fi
done

# Builds FILES_TO_CHECK from BASE_FILES for the current rule.
# It removes everything matching (partially) one of the EXCLUDES and afterwards
# adds every file from ALL_FILES whose name matches one of the INCLUDES globs.
# Meaning "includes" always takes highest priority.
select_files() {
  local file exclude include excluded
  local filter_all=false
  local selected=()

  for exclude in "${EXCLUDES[@]}"; do
    if [[ "$exclude" == "*" ]]; then
      filter_all=true
    fi
  done

  if [[ "$filter_all" == false ]]; then
    for file in "${BASE_FILES[@]}"; do
      excluded=false
      for exclude in "${EXCLUDES[@]}"; do
        if [[ -n "$exclude" && "$file" == *"$exclude"* ]]; then
          excluded=true
          break
        fi
      done
      if [[ "$excluded" == false ]]; then
        selected+=("$file")
      fi
    done
  fi

  for include in "${INCLUDES[@]}"; do
    if [[ -z "$include" ]]; then
      continue
    fi
    for file in "${ALL_FILES[@]}"; do
      # shellcheck disable=SC2053 # the include is intentionally a glob
      if [[ "${file##*/}" == $include ]]; then
        selected+=("$file")
      fi
    done
  done

  FILES_TO_CHECK=()
  if [ "${#selected[@]}" -gt 0 ]; then
    # remove duplicates (a file may be matched by several includes)
    mapfile -t FILES_TO_CHECK < <(printf '%s\n' "${selected[@]}" | sort -u)
  fi
}

print_result() {
  local result=$1
  local title=$2
  local file=$3
  local not=$4
  local is_first=$5

  if [[ "$is_first" == true ]]; then
    echo ""
  fi
  echo ""
  if [[ -n "$result" ]]; then
    echo "$result"
    echo ""
  fi
  printf "❌ Violation: '%s' " "$title"
  if [[ "$not" == true ]]; then
    printf "not "
  fi
  printf "found in '%s'" "$file"
  echo ""
}

mapfile -t RULES_ARRAY < <(jq -c ".[]" "$RULES_FILE")

for rule in "${RULES_ARRAY[@]}"; do
  TITLE=$(jq -r ".title" <<<"$rule")
  REGEX=$(jq -r ".rule" <<<"$rule")
  MUST_CONTAIN=$(jq -r ".mustContain // false" <<<"$rule")

  mapfile -t GREP_ARGS < <(jq -r ".args // [] | .[]" <<<"$rule")
  mapfile -t EXCLUDES < <(jq -r ".excludes // [] | .[]" <<<"$rule")
  mapfile -t INCLUDES < <(jq -r ".includes // [] | .[]" <<<"$rule")

  select_files

  printf "🔎 %s " "$TITLE"

  if [ "${#FILES_TO_CHECK[@]}" -eq 0 ]; then
    echo "⚠️ Warning: No files found for this rule!"
    continue
  fi

  no_violation=true
  is_first=true
  for file in "${FILES_TO_CHECK[@]}"; do
    # probably not the most efficient way of doing things, but it should be
    # fine since the script will likely only be used every now and then
    # anyways (and this way comments are ignored from the rules).
    # An escaped percent sign (\%) is not the start of a comment.
    contents=$(sed -E 's/([^\\]|^) *%.*/\1/' "$file")

    if [ "$MUST_CONTAIN" == "true" ]; then
      # grep for "must exist"
      if ! grep "${GREP_ARGS[@]}" -Eq -e "$REGEX" <<<"$contents"; then
        print_result "" "$TITLE" "$file" true "$is_first"
        no_violation=false
        is_first=false
        EXIT_CODE=1
      fi
    else
      # grep for "must not exist"
      if result=$(grep "${GREP_ARGS[@]}" --color=always -En -e "$REGEX" <<<"$contents"); then
        print_result "$result" "$TITLE" "$file" false "$is_first"
        no_violation=false
        is_first=false
        EXIT_CODE=1
      fi
    fi
  done

  if [[ "$no_violation" == true ]]; then
    printf "✅\n"
  else
    echo "----------------------------------------------------------------"
  fi
done

exit "$EXIT_CODE"
