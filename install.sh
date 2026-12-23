#!/bin/sh
# Installs or updates Monopoly for the current user:
#   curl -fsSL https://raw.githubusercontent.com/ManyGlue0/Monopoly/main/install.sh | sh
# It goes to ~/.local/share/monopoly with a link in ~/.local/bin. MONOPOLY_INSTALL names another folder, which then has
# all of it, and MONOPOLY_VERSION an older release, like v0.1.0.
set -eu

main() {
    fail() { echo "error: $*" >&2; exit 1; }
    [ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || fail "there is no program for $(uname -sm), only for Linux on x86-64"

    releases=${MONOPOLY_RELEASES:-https://github.com/ManyGlue0/Monopoly/releases}
    case ${MONOPOLY_VERSION:-latest} in
        latest) from=$releases/latest/download ;;
        *) from=$releases/download/$MONOPOLY_VERSION ;;
    esac
    if [ -n "${MONOPOLY_INSTALL:-}" ]; then
        folder=$MONOPOLY_INSTALL bin=
    else
        folder=${XDG_DATA_HOME:-$HOME/.local/share}/monopoly bin=$HOME/.local/bin
    fi

    file=monopoly-linux-x64.tar.gz
    mkdir -p "$(dirname "$folder")"
    # beside the folder, so that moving it there takes no time
    new=$(mktemp -d "$folder.XXXXXX")
    trap 'rm -rf "$new"' EXIT
    trap 'exit 1' HUP INT TERM
    echo "Downloading $from/$file"
    for name in $file $file.sha256; do
        if command -v curl > /dev/null; then
            curl -fL --retry 3 --progress-bar -o "$new/$name" "$from/$name" || fail "the download has failed"
        elif command -v wget > /dev/null; then
            wget -q -O "$new/$name" "$from/$name" || fail "the download has failed"
        else
            fail "curl or wget is needed"
        fi
    done
    (cd "$new" && sha256sum -c --quiet "$file.sha256") || fail "the download is damaged, try again"
    tar -xzf "$new/$file" -C "$new"
    "$new/monopoly/monopoly" --version > /dev/null || fail "the program does not run on this system"

    # only a folder with nothing but a release in it is replaced
    if [ -e "$folder" ]; then
        [ -d "$folder" ] || fail "$folder is not a folder"
        other=$(ls -A "$folder" | grep -vxE 'monopoly|README\.md|LICENSE|NOTICE|THIRD_PARTY_LICENSES\.txt|docs' || true)
        [ -z "$other" ] || fail "$folder has something else in it: $(echo "$other" | head -n 1)"
        mv "$folder" "$new/old"
    fi
    mv "$new/monopoly" "$folder" || { [ ! -e "$new/old" ] || mv "$new/old" "$folder"; exit 1; }
    echo "Installed $("$folder/monopoly" --version) in $folder"

    command=$folder/monopoly
    if [ -n "$bin" ]; then
        mkdir -p "$bin"
        if [ -e "$bin/monopoly" ] && [ ! -L "$bin/monopoly" ]; then
            fail "$bin/monopoly is another program, so no link was made to $folder/monopoly"
        fi
        ln -sf "$folder/monopoly" "$bin/monopoly"
        case :$PATH: in
            *:"$bin":*) command=monopoly ;;
            *) echo "Add $bin to your PATH to start it as \`monopoly\`." ;;
        esac
    fi
    command -v nvidia-smi > /dev/null || echo "No NVIDIA driver was found. Monopoly needs one, and an RTX 20 card or later."
    echo "Try: $command chat lfm3-1.7b"
}

# all of the script has arrived when this line has
main
