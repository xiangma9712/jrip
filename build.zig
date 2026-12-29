const std = @import("std");
const builtin = @import("builtin");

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

    const zon = @import("build.zig.zon");
    const build_options = b.addOptions();
    build_options.addOption(bool, "enable_metal", enable_metal);
    build_options.addOption(bool, "enable_neon", enable_neon);
    build_options.addOption([]const u8, "version", zon.version);
    const build_options_mod = build_options.createModule();

    const c_flags: []const []const u8 = switch (optimize) {
        .Debug => &.{ "-std=c11", "-O0", "-g", "-Wall", "-Wextra", "-Werror" },
        .ReleaseSafe => &.{ "-std=c11", "-O2", "-g", "-Wall", "-Wextra", "-Werror" },
        .ReleaseFast => &.{ "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror" },
        .ReleaseSmall => &.{ "-std=c11", "-Os", "-Wall", "-Wextra", "-Werror" },
    };
    const objc_flags: []const []const u8 = switch (optimize) {
        .Debug => &.{ "-fobjc-arc", "-O0", "-g", "-Wall", "-Wextra", "-Werror" },
        .ReleaseSafe => &.{ "-fobjc-arc", "-O2", "-g", "-Wall", "-Wextra", "-Werror" },
        .ReleaseFast => &.{ "-fobjc-arc", "-O3", "-Wall", "-Wextra", "-Werror" },
        .ReleaseSmall => &.{ "-fobjc-arc", "-Os", "-Wall", "-Wextra", "-Werror" },
    };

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
}
