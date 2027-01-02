# Generates web_assets.hpp containing byte-array literals for index.html, styles.css, and app.js.
# Avoids MSVC C2026 raw-string-literal size limits completely.

foreach(var IN_HTML IN_CSS IN_JS OUT_HPP)
    if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
        message(FATAL_ERROR "embed_web.cmake: missing required variable ${var}")
    endif()
endforeach()

function(emit_byte_array input_path symbol_name out_var)
    file(READ "${input_path}" hex_data HEX)
    string(LENGTH "${hex_data}" hex_len)
    math(EXPR byte_len "${hex_len} / 2")

    if(byte_len EQUAL 0)
        set(body "    0x00")
    else()
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," body "${hex_data}")
        # Append a null terminator byte for convenient C-string compatibility
        set(body "${body}0x00")
        # Wrap every 16 bytes (16 * 5 = 80 chars) for readable, compiler-friendly output
        string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){16})" "\\1\n    " body "${body}")
        set(body "    ${body}")
    endif()

    set(snippet
"inline constexpr unsigned char ${symbol_name}[] = {
${body}
};
inline constexpr std::size_t ${symbol_name}Len = ${byte_len}u;
")
    set(${out_var} "${snippet}" PARENT_SCOPE)
endfunction()

emit_byte_array("${IN_HTML}" "kWebIndexHtml" html_arr)
emit_byte_array("${IN_CSS}"  "kWebStylesCss" css_arr)
emit_byte_array("${IN_JS}"   "kWebAppJs"     js_arr)

get_filename_component(out_dir "${OUT_HPP}" DIRECTORY)
file(MAKE_DIRECTORY "${out_dir}")

file(WRITE "${OUT_HPP}"
"#pragma once
#include <cstddef>

namespace pcore::assets {

${html_arr}
${css_arr}
${js_arr}
} // namespace pcore::assets
")
