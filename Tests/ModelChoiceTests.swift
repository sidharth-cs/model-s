import XCTest

/// Same assertions as `runModelChoiceChecks`, so `xcodebuild test` covers them
/// when Xcode is available. `scripts/logic-check-main.swift` runs them without it.
final class ModelChoiceTests: XCTestCase {
    func testModelChoice() throws {
        try runModelChoiceChecks()
    }

    func testPaintQuant() throws {
        try runPaintQuantChecks()
    }

    func testPlainSchedule() throws {
        try runPlainScheduleChecks()
    }
}
