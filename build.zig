const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const resolved_target = target.result;
    const is_darwin = resolved_target.os.tag == .macos;
    const is_arm64 = resolved_target.cpu.arch == .aarch64;

    const enable_metal = b.option(
        bool,
        "metal",
        "Enable Apple Silicon Metal GPU backend (default: true on native macOS ARM64)",
    ) orelse (is_darwin and is_arm64 and target.query.isNative());

    const enable_neon = b.option(
        bool,
        "neon",
        "Enable hand-tuned ARM64 NEON C kernel (default: true on aarch64)",
    ) orelse is_arm64;

    const build_options = b.addOptions();
    build_options.addOption(bool, "enable_metal", enable_metal);
    build_options.addOption(bool, "enable_neon", enable_neon);

    // Public Core OSS Zig module (`@import("jrip")`)
    const jrip_mod = b.addModule("jrip", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    jrip_mod.addOptions("build_options", build_options);
    jrip_mod.addIncludePath(b.path("include"));
    jrip_mod.addIncludePath(b.path("src/simd"));
    jrip_mod.addIncludePath(b.path("src/metal"));

    if (enable_neon) {
        jrip_mod.addCSourceFile(.{
            .file = b.path("src/simd/neon_arm64.c"),
            .flags = &.{ "-std=c11", "-O3", "-Wall", "-Wextra" },
        });
    }

    if (enable_metal) {
        jrip_mod.addCSourceFile(.{
            .file = b.path("src/metal/metal_bridge.m"),
            .flags = &.{ "-fobjc-arc", "-O3", "-Wall", "-Wextra" },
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
                .{ .name = "build_options", .module = build_options.createModule() },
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

    const test_step = b.step("test", "Run jrip unit tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
}
