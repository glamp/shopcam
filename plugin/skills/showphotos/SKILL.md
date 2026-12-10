---
name: showphotos
description: Open the user's recent shopcam photos in Preview on their Mac so they can check them. Use when the user wants to see, check or confirm which photos Claude has.
user-invocable: true
argument-hint: "[N, default 1]"
---

# /shopcam:showphotos [N]

Call the shopcam MCP tool `show_snaps` with n = N from $ARGUMENTS (default 1;
"all from today" etc.: use `list_snaps` and pass `ids`). Reply with one line
saying which photos opened (times + notes). Don't look at the images yourself
unless asked.
