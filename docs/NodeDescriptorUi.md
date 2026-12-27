# Dependent controls in node descriptors

`ChoicesBy` and `EnabledWhen` are optional UI metadata on input sockets and
parameters. Declare them in `ZENO_DEFNODE`, alongside the type, name, default
and documentation. Existing descriptors keep their existing syntax and behavior.

```cpp
ZENO_DEFNODE(ExampleNode)({
    {
        {"enum Low High", "quality", "Low"},
        {"enum Preview Final", "mode", "Preview", "",
            ChoicesBy("quality", {
                {"Low",  {"Preview"}},
                {"High", {"Preview", "Final"}}
            })},
        {"int", "samples", "16", "",
            EnabledWhen(Equal("mode", "Final"), "Choose Final mode to edit samples.")}
    },
    {}, {}, {"example"}
});
```

These are ordinary C++ data structures in `zeno/core/DescriptorUi.h`. They do
not contain Qt types, callbacks or a string expression language.
The braces in `ZENO_DEFNODE` are C++ initialization, not JSON syntax. The macro
and legacy declaration forms are unchanged; the fifth argument is an optional
typed constructor argument.

## Conditions and composition

- `Equal(name, value)` supports strings, booleans and numbers.
- `Less(name, threshold)` and `AtLeast(name, threshold)` compare numbers.
- `NonEmpty(name)` tests a string or path.
- `Connected(name)` tests for a wire or net label.
- `AllOf({...})`, `AnyOf({...})` and `Not(condition)` compose conditions.

Bare names resolve to inputs first, then parameters. Use `input:name` or
`param:name` to select a namespace explicitly.

A field can carry several declarations in its fifth argument:

```cpp
{"enum A B C", "choice", "A", "",
    {
        ChoicesBy("quality", {{"Low", {"A", "B"}}, {"High", {"B", "C"}}}),
        ChoicesBy(Connected("source"), {"B"}),
        EnabledWhen(Equal("editable", true), "Enable editing first.")
    }
},
```

Multiple choice restrictions intersect, preserving the original enum order.
The conditional overload restricts choices when its condition is true and adds
no restriction when false. Multiple enable conditions must all hold.

## Connected inputs and saved values

Connected values are unknown to the editor; stored defaults are not treated as
their evaluated values. An unknown menu selector exposes the union of its
declared possibilities. Unknown conditional restrictions do not remove choices.
Unknown enable conditions remain editable, while a known false term in `AllOf`
still disables its control. `Connected` itself has a known boolean result.

Presentation updates do not change values, remove connections or create undo
commands. A saved choice that is no longer available is shown as an unsupported,
unselectable entry; it is never silently replaced. Filtered menu contents and
computed enable states are not persisted as edits.

`EnabledWhen` controls editing. It does not skip graph evaluation or change a
node's `apply()` behavior. Nodes still need execution-time validation where
invalid connected values would otherwise cause a problem.

## Layers

1. `getCoreDescs()` keeps its original legacy text parser for existing fields,
   defaults and categories. A separate additive step reads UI annotations from
   the registered C++ descriptors. JSON is used to serialize the annotations
   and saved `.zsg` descriptor snapshots, not to interpret `ZENO_DEFNODE`.
2. `NodeParamModel` evaluates conditions against raw parameter values and
   notifies affected dependencies through `ROLE_PARAM_UI_STATE`. Declarations
   are retained separately from mutable widget properties, so changing a
   widget's settings does not erase its rules, and model copies keep them.
3. The generic Qt binding displays that state in graph controls and the property
   panel. It contains no node names or light-specific rules.

The `.zsg` descriptor snapshot retains the declarations. They are not duplicated
in each widget's saved settings. Files without metadata continue to load normally.
`group-line` remains the existing mechanism for node sections.
