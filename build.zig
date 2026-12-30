const std = @import("std");
const builtin = @import("builtin");

const SanitizeMode = enum { none, asan_ubsan, tsan };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const resolved_target = target.result;
    const is_darwin = resolved_target.os.tag == .macos;
    const is_arm64 = resolved_target.cpu.arch == .aarch64;

    const enable_metal = b.option(
        bool,
        "metal",
        "Enable Apple Silicon Metal GPU backend (default: true on macOS host targeting macOS ARM64)",
    ) orelse (is_darwin and is_arm64 and builtin.os.tag == .macos);

    if (enable_metal and !is_darwin) {
        @panic("Metal backend (-Dmetal=true) requires a macOS target");
    }

    const enable_neon = b.option(
        bool,
        "neon",
        "Enable hand-tuned ARM64 NEON C kernel (default: true on aarch64)",
    ) orelse is_arm64;

    const werror = b.option(
        bool,
        "werror",
        "Treat C/ObjC compiler warnings as errors (default: false)",
    ) orelse false;

    const sanitize = b.option(
        SanitizeMode,
        "sanitize",
        "Enable C/ObjC sanitizers: none | asan_ubsan | tsan (default: none)",
    ) orelse .none;

    const zon = @import("build.zig.zon");
    const build_options = b.addOptions();
    build_options.addOption(bool, "enable_metal", enable_metal);
    build_options.addOption(bool, "enable_neon", enable_neon);
    build_options.addOption([]const u8, "version", zon.version);
    const build_options_mod = build_options.createModule();

    const opt_flag: []const u8 = switch (optimize) {
        .debug => "-O0",
        .safe => "-O2",
        .fast => "-O3",
        .small => "-Os",
    };

    var c_flag_list: std.ArrayList([]const u8) = .empty;
    c_flag_list.appendSlice(b.allocator, &.{ "-std=c11", opt_flag, "-Wall", "-Wextra" }) catch @panic("OOM");
    if (optimize == .debug or optimize == .safe) c_flag_list.append(b.allocator, "-g") catch @panic("OOM");
    if (werror) c_flag_list.append(b.allocator, "-Werror") catch @panic("OOM");

    var objc_flag_list: std.ArrayList([]const u8) = .empty;
    objc_flag_list.appendSlice(b.allocator, &.{ "-fobjc-arc", opt_flag, "-Wall", "-Wextra" }) catch @panic("OOM");
    if (optimize == .debug or optimize == .safe) objc_flag_list.append(b.allocator, "-g") catch @panic("OOM");
    if (werror) objc_flag_list.append(b.allocator, "-Werror") catch @panic("OOM");

    if (sanitize != .none and is_darwin) {
        @panic("On macOS, Zig 0.17.1's linker cannot link Xcode zippered clang_rt dylibs (and Clang 22 vs Apple Clang ASan ABI differs). Use `zig build sanitize` instead.");
    }

    switch (sanitize) {
        .none => {},
        .asan_ubsan => {
            c_flag_list.appendSlice(b.allocator, &.{ "-fsanitize=address,undefined", "-fno-omit-frame-pointer" }) catch @panic("OOM");
            objc_flag_list.appendSlice(b.allocator, &.{ "-fsanitize=address,undefined", "-fno-omit-frame-pointer" }) catch @panic("OOM");
        },
        .tsan => {
            c_flag_list.appendSlice(b.allocator, &.{ "-fsanitize=thread", "-fno-omit-frame-pointer" }) catch @panic("OOM");
            objc_flag_list.appendSlice(b.allocator, &.{ "-fsanitize=thread", "-fno-omit-frame-pointer" }) catch @panic("OOM");
        },
    }

    const c_flags = c_flag_list.items;
    const objc_flags = objc_flag_list.items;

    // Public Core OSS Zig module (`@import("jrip")`)
    const jrip_mod = b.addModule("jrip", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    jrip_mod.addImport("build_options", build_options_mod);
    jrip_mod.addIncludePath(b.path("src/simd"));
    jrip_mod.addIncludePath(b.path("src/metal"));

    if (enable_neon) {
        jrip_mod.addCSourceFile(.{
            .file = b.path("src/simd/neon_arm64.c"),
            .flags = c_flags,
        });
    }

    const macos_sdk_root: ?[]const u8 = if (enable_metal and builtin.os.tag == .macos and !target.query.isNative())
        std.mem.trim(u8, b.run(&.{ "xcrun", "--show-sdk-path" }), " \r\n\t")
    else
        null;

    if (enable_metal) {
        if (macos_sdk_root) |sdk_root| {
            jrip_mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ sdk_root, "System/Library/Frameworks" }) });
            jrip_mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ sdk_root, "usr/include" }) });
            jrip_mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ sdk_root, "usr/lib" }) });
        }
        jrip_mod.addCSourceFile(.{
            .file = b.path("src/metal/metal_bridge.m"),
            .flags = objc_flags,
        });
        jrip_mod.linkFramework("Foundation", .{});
        jrip_mod.linkFramework("Metal", .{});
    }

    // Exportable C ABI static library (`libjrip.a` + `include/jrip.h`)
    const lib = b.addLibrary(.{
        .linkage = .static,
        .name = "jrip",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_abi.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "jrip", .module = jrip_mod },
                .{ .name = "build_options", .module = build_options_mod },
            },
        }),
    });
    lib.installHeader(b.path("include/jrip.h"), "jrip.h");
    b.installArtifact(lib);

    // Generic JSONL scanner CLI (`jrip`)
    const exe = b.addExecutable(.{
        .name = "jrip",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "jrip", .module = jrip_mod },
                .{ .name = "build_options", .module = build_options_mod },
            },
        }),
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run the jrip CLI");
    run_step.dependOn(&run_cmd.step);

    // Unit tests for core module and CLI
    const mod_tests = b.addTest(.{
        .root_module = jrip_mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);

    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    const c_test_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    c_test_mod.addCSourceFile(.{
        .file = b.path("tests/c_abi_test.c"),
        .flags = c_flags,
    });
    c_test_mod.addIncludePath(b.path("include"));
    c_test_mod.linkLibrary(lib);
    if (enable_metal) {
        if (macos_sdk_root) |sdk_root| {
            c_test_mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ sdk_root, "System/Library/Frameworks" }) });
            c_test_mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ sdk_root, "usr/include" }) });
            c_test_mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ sdk_root, "usr/lib" }) });
        }
        c_test_mod.linkFramework("Foundation", .{});
        c_test_mod.linkFramework("Metal", .{});
    }
    const c_test_exe = b.addExecutable(.{
        .name = "c_abi_test",
        .root_module = c_test_mod,
    });
    const run_c_test = b.addRunArtifact(c_test_exe);

    const test_step = b.step("test", "Run jrip unit tests and C ABI integration test");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
    test_step.dependOn(&run_c_test.step);

    // Native C/ObjC sanitizer verification using system `cc` (handles Xcode ASan/UBSan/TSan runtimes cleanly).
    // Uses a Zig-only static library (no bundled C/ObjC objects) to avoid archive-shadowing fragility.
    const sanitize_step = b.step("sanitize", "Run ASan+UBSan and TSan on C/ObjC kernels and C11 ABI test");
    if (!target.query.isNative()) {
        const fail_cmd = b.addSystemCommand(&.{ "sh", "-c", "echo 'error: zig build sanitize requires a native host target' >&2; exit 1" });
        sanitize_step.dependOn(&fail_cmd.step);
    } else {
        const jrip_san_mod = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        jrip_san_mod.addImport("build_options", build_options_mod);
        jrip_san_mod.addIncludePath(b.path("src/simd"));
        jrip_san_mod.addIncludePath(b.path("src/metal"));

        const lib_san_zig = b.addLibrary(.{
            .linkage = .static,
            .name = "jrip_san_zig",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/c_abi.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "jrip", .module = jrip_san_mod },
                    .{ .name = "build_options", .module = build_options_mod },
                },
            }),
        });

        inline for (.{
            .{ .name = "asan_ubsan", .flag = "-fsanitize=address,undefined" },
            .{ .name = "tsan", .flag = "-fsanitize=thread" },
        }) |san| {
            const link_cmd = b.addSystemCommand(&.{
                "cc",
                "-std=c11",
                "-O1",
                "-g",
                "-Wall",
                "-Wextra",
            });
            if (werror) link_cmd.addArg("-Werror");
            if (!is_darwin) link_cmd.addArg("-pthread");
            link_cmd.addArgs(&.{ san.flag, "-fno-omit-frame-pointer", "-I" });
            link_cmd.addDirectoryArg(b.path("include"));
            link_cmd.addFileArg(b.path("tests/c_abi_test.c"));

            if (enable_neon) {
                const neon_cc = b.addSystemCommand(&.{
                    "cc",
                    "-std=c11",
                    "-O1",
                    "-g",
                    "-Wall",
                    "-Wextra",
                });
                if (werror) neon_cc.addArg("-Werror");
                if (!is_darwin) neon_cc.addArg("-pthread");
                neon_cc.addArgs(&.{ san.flag, "-fno-omit-frame-pointer", "-I" });
                neon_cc.addDirectoryArg(b.path("src/simd"));
                neon_cc.addArg("-c");
                neon_cc.addFileArg(b.path("src/simd/neon_arm64.c"));
                neon_cc.addArg("-o");
                const neon_obj = neon_cc.addOutputFileArg("neon_" ++ san.name ++ ".o");
                link_cmd.addFileArg(neon_obj);
            }

            if (enable_metal) {
                const metal_cc = b.addSystemCommand(&.{
                    "cc",
                    "-fobjc-arc",
                    "-O1",
                    "-g",
                    "-Wall",
                    "-Wextra",
                });
                if (werror) metal_cc.addArg("-Werror");
                metal_cc.addArgs(&.{ san.flag, "-fno-omit-frame-pointer", "-I" });
                metal_cc.addDirectoryArg(b.path("src/metal"));
                metal_cc.addArg("-c");
                metal_cc.addFileArg(b.path("src/metal/metal_bridge.m"));
                metal_cc.addArg("-o");
                const metal_obj = metal_cc.addOutputFileArg("metal_" ++ san.name ++ ".o");
                link_cmd.addFileArg(metal_obj);
            }

            link_cmd.addArtifactArg(lib_san_zig);
            if (!is_darwin) link_cmd.addArg("-pthread");
            if (enable_metal) {
                link_cmd.addArgs(&.{ "-framework", "Foundation", "-framework", "Metal" });
            }
            link_cmd.addArg("-o");
            const out_bin = link_cmd.addOutputFileArg("jrip_" ++ san.name);

            const run_san = std.Build.Step.Run.create(b, "run " ++ san.name);
            run_san.addFileArg(out_bin);
            sanitize_step.dependOn(&run_san.step);
        }
    }

    // Pure-Zig mutation testing runner (`zig build mutate`, `-- --check`, or `-- <filter>`).
    const mutate_exe = b.addExecutable(.{
        .name = "mutate_runner",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/mutate.zig"),
            .target = b.graph.host,
            .optimize = .safe,
            .link_libc = true,
        }),
    });
    const run_mutate = b.addRunArtifact(mutate_exe);
    run_mutate.addArg(b.graph.zig_exe);
    run_mutate.setCwd(b.path("."));
    run_mutate.addPassthruArgs();
    const mutate_step = b.step("mutate", "Run pure-Zig mutation testing suite (26 mutants)");
    mutate_step.dependOn(&run_mutate.step);
}
