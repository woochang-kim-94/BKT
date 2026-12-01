# Writes OUT, a header defining GIT_COMMIT_HASH, from the state of SRC at
# BUILD time: the short hash, with "+" appended when tracked files are
# modified. Rewritten only when the text changes, so a build with nothing new
# recompiles nothing.
execute_process(COMMAND git rev-parse --short HEAD
                WORKING_DIRECTORY ${SRC} OUTPUT_VARIABLE hash
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git status --porcelain --untracked-files=no
                WORKING_DIRECTORY ${SRC} OUTPUT_VARIABLE modified
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(hash STREQUAL "")
  set(hash "unknown")
elseif(NOT modified STREQUAL "")
  set(hash "${hash}+")
endif()
set(text "#pragma once\n#define GIT_COMMIT_HASH \"${hash}\"\n")
if(EXISTS ${OUT})
  file(READ ${OUT} old)
else()
  set(old "")
endif()
if(NOT old STREQUAL text)
  file(WRITE ${OUT} "${text}")
endif()
